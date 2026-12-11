# ruff: noqa: F811 — `pdeck` and `pws` are fixtures imported from other tests
"""Voice on a public page (public_voice): the owner's setting, the key that
pays, the agent's answers read aloud sentence by sentence as they stream (a
fake Soniox realtime TTS), and visitors' voice messages."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import pytest

from captain_claw.flight_deck import public_voice as pv
from captain_claw.flight_deck import soniox_routes
from test_flight_deck.test_agent_sharing import ADMIN, HTTP_FD, REF, _hdr, _recv_json
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _bearer,
    _client,
    _codes,
    _guest_token,
    _open_visitor,
    _publish,
    _set,
    _visitor_token,
    pdeck,
    pws,
)

PCM = base64.b64encode(b"\x01\x00" * 8).decode()


class FakeSoniox:
    """Soniox's realtime TTS socket: two audio chunks then ``terminated`` for
    each stream's ``text_end``; ``terminated`` at once for a ``cancel``."""

    def __init__(self, fail: dict | None = None):
        self.sent: list[dict] = []
        self.inbox: asyncio.Queue | None = None
        self.closed = False
        self.fail = fail

    def _box(self) -> asyncio.Queue:
        if self.inbox is None:
            self.inbox = asyncio.Queue()
        return self.inbox

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        sid = msg.get("stream_id")
        if self.fail and msg.get("text_end"):
            await self._box().put({"stream_id": sid, **self.fail})
        elif msg.get("text_end"):
            for last in (False, True):
                await self._box().put({"stream_id": sid, "audio": PCM, "audio_end": last})
            await self._box().put({"stream_id": sid, "terminated": True})
        elif msg.get("cancel"):
            await self._box().put({"stream_id": sid, "terminated": True})

    async def recv(self) -> str:
        return json.dumps(await self._box().get())

    async def close(self) -> None:
        self.closed = True

    def texts(self) -> list[str]:
        return [m["text"] for m in self.sent if "text" in m]

    def configs(self) -> list[dict]:
        return [m for m in self.sent if "voice" in m]


class FakeConn:
    def __init__(self):
        self.frames: list[dict] = []
        self.closed = False
        self.ref = REF
        self.reader = None

    async def send(self, frame: dict) -> None:
        self.frames.append(frame)

    def kinds(self) -> list[tuple[str, int]]:
        return [(f["type"], f.get("id", 0)) for f in self.frames]


class FakeDB:
    def __init__(self, voice: dict | None = None):
        self.voice = voice if voice is not None else {"on": True, "language": "hr", "voice": "Emma"}

    async def get_public_agent(self, ref):
        return {"agent_ref": ref, "owner_id": "owner-1", "slug": "ana", "enabled": 1, "paused": 0,
                "held": "", "settings": json.dumps({"voice": self.voice})}

    async def get_user_by_id(self, uid):
        return {"id": uid, "role": "user"}


@pytest.fixture
def soniox(monkeypatch):
    sock = FakeSoniox()

    async def _open(key):
        assert key == "sk-owner"
        return sock

    async def _key(db, owner):
        return "sk-owner"

    monkeypatch.setattr(pv, "_open_soniox", _open)
    monkeypatch.setattr(pv, "page_key", _key)
    return sock


def _frame(kind: str, **kw) -> str:
    return json.dumps({"type": kind, **kw})


def _stream(text: str) -> str:
    return _frame("response_stream", text=text, label="conversation")


def _answer(text: str, **kw) -> str:
    return _frame("chat_message", role="assistant", content=text, **kw)


async def _until(cond, timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


def _reader(conn: FakeConn, db: FakeDB | None = None, heard: pv._Heard | None = None) -> pv.Reader:
    return pv.Reader(conn, db or FakeDB(), owner="owner-1", ref=REF, slug="ana", key="sk-owner",
                     language="hr", voice="Emma", heard=heard)


@pytest.fixture(autouse=True)
def _nothing_heard():
    """What visitors heard is kept per chat for the deck's life: not between tests."""
    pv._HEARD.clear()
    yield
    pv._HEARD.clear()


# ── The setting and the text ─────────────────────────────────────────────


def test_clean_voice():
    assert pv.clean_voice({"on": True, "language": "HR", "voice": "emma"}) == {
        "on": True, "language": "hr", "voice": "Emma"}
    assert pv.clean_voice({}) == {"on": False, "language": "en", "voice": "Adrian"}
    for bad in ({"on": "yes"}, {"language": "xx"}, {"voice": "Nobody"}, "on"):
        with pytest.raises(ValueError):
            pv.clean_voice(bad)
    assert pv.load_voice({"voice": {"language": "xx"}})["on"] is False
    assert pv.load_voice({}) == {"on": False, "language": "en", "voice": "Adrian"}
    names = [x["code"] for x in pv.options()["languages"]]
    assert "hr" in names and "en" in names and len(names) == len(pv.LANGUAGES)


def test_visible_and_speakable():
    assert pv.visible("<think>plan it</think>Hello. <think>still") == "Hello. "
    assert pv.visible("Run this:\n```sh\nls -la\n```\nDone.") == "Run this:\n\nDone."
    assert pv.visible("Half a block:\n```py\nx = 1") == "Half a block:\n"
    assert pv.visible("Answer.\nSUGGESTED NEXT STEPS\n1. More") == "Answer."
    said = pv.speakable("## Your plan\n- **Monday**: read [the guide](https://x.test/g)\n"
                        "- Open saved/visitors/a1/report.docx\nSee https://x.test too.")
    assert said == "Your plan. Monday: read the guide. Open report.docx. See too."
    assert pv.speakable("| Day | Hours |\n|---|---|\n| Monday | 9–17 |") == "Day, Hours. Monday, 9–17."


# ── Reading aloud ─────────────────────────────────────────────────────────


async def test_sentences_are_read_as_they_stream(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_stream("Hello there. How"))
    await _until(lambda: ("fd_speech", 1) in conn.kinds())
    # The first sentence went before the rest was written.
    assert soniox.texts() == ["Hello there."]
    r.frame(_stream(" are you? I am"))
    r.frame(_answer("Hello there. How are you? I am **fine**."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert " ".join(soniox.texts()) == "Hello there. How are you? I am fine."
    cfg = soniox.configs()[0]
    assert cfg["language"] == "hr" and cfg["voice"] == "Emma" and cfg["audio_format"] == "pcm_s16le"
    assert cfg["sample_rate"] == pv.SAMPLE_RATE and "api_key" not in cfg  # the key goes in the header
    speech = [f for f in conn.frames if f["type"] == "fd_speech"]
    assert speech and all(f["pcm"] == PCM and f["rate"] == 24000 and f["id"] == 1 for f in speech)
    # The next answer is the next id; turn_end after it changes nothing.
    r.frame(_answer("Second answer."))
    r.frame(_frame("status", status="ready", turn_end="t1"))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    assert soniox.texts()[-1] == "Second answer."
    r.close()


async def test_text_before_a_tool_call_is_not_read(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_stream("Let me check"))
    r.frame(_frame("thinking", text="Searching", tool="web_search", phase="start"))
    r.frame(_stream("It is 4 degrees."))
    r.frame(_answer("It is 4 degrees."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert soniox.texts() == ["It is 4 degrees."]
    r.close()


async def test_not_read_replays_sidelines_or_other_streams(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_answer("Old answer.", replay=True))
    r.frame(_answer("A check-in.", proactive=True))
    r.frame(_answer("Scheduled.", automation_lane="cron"))
    r.frame(_frame("response_stream", text="A title. ", label="session_title"))
    r.frame(_frame("chat_message", role="user", content="Hi."))
    await asyncio.sleep(0.05)
    assert soniox.sent == [] and conn.frames == []
    r.close()


async def test_stop_drops_the_rest_of_the_answer(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_stream("One. "))
    await _until(lambda: ("fd_speech", 1) in conn.kinds())
    r.stop()
    r.frame(_stream("Two. Three. "))
    r.frame(_answer("One. Two. Three."))
    await asyncio.sleep(0.05)
    assert soniox.texts() == ["One."]
    # The next answer is read again.
    r.frame(_answer("Four."))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    assert soniox.texts() == ["One.", "Four."]
    r.close()


async def test_owner_turned_voice_off(soniox):
    conn = FakeConn()
    r = _reader(conn, FakeDB({"on": False, "language": "en", "voice": "Adrian"}))
    r.frame(_answer("Hello."))
    await _until(lambda: any(f["type"] == "fd_speech_error" for f in conn.frames))
    assert conn.frames[-1]["code"] == "off" and soniox.sent == [] and r.closed


async def test_a_soniox_error_skips_that_answer(monkeypatch):
    sock = FakeSoniox(fail={"error_code": 429, "error_type": "rate_limited", "error_message": "too many"})

    async def _open(key):
        return sock

    async def _key(db, owner):
        return "sk-owner"

    monkeypatch.setattr(pv, "_open_soniox", _open)
    monkeypatch.setattr(pv, "page_key", _key)
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_stream("One. Two. "))
    await _until(lambda: any(f["type"] == "fd_speech_error" for f in conn.frames))
    err = next(f for f in conn.frames if f["type"] == "fd_speech_error")
    assert err == {"type": "fd_speech_error", "id": 1, "message": pv.BUSY_TEXT}
    assert sock.closed
    r.close()


async def test_a_long_answer_is_cut(soniox, monkeypatch):
    monkeypatch.setattr(pv, "SPOKEN_MAX", 40)
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_answer("This is a fairly long sentence. And another one that goes on. And more."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert sum(len(t) for t in soniox.texts()) <= 41
    r.close()


# ── Each answer read once ─────────────────────────────────────────────────


def _said(sock: FakeSoniox) -> str:
    return " ".join(sock.texts())


async def test_a_final_message_spaced_otherwise_isnt_read_again(soniox):
    conn = FakeConn()
    r = _reader(conn)
    # Streamed after a blank line, final without it (and spaced otherwise).
    r.frame(_stream("\n\nHello there. How are you"))
    await _until(lambda: ("fd_speech", 1) in conn.kinds())
    r.frame(_answer("Hello there.  How are *you*?"))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert _said(soniox) == "Hello there. How are you?"
    r.close()


async def test_a_final_message_with_the_words_before_a_tool_reads_only_the_rest(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_stream("Let me check that. "))
    await _until(lambda: ("fd_speech", 1) in conn.kinds())
    r.frame(_frame("thinking", text="Searching", tool="web_search", phase="start"))
    r.frame(_stream("It is sunny today. Enjoy"))
    r.frame(_answer("Let me check that.\n\nIt is **sunny** today. Enjoy!"))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert _said(soniox) == "Let me check that. It is sunny today. Enjoy!"
    r.close()


async def test_a_reworded_final_message_isnt_read_again(soniox):
    conn = FakeConn()
    r = _reader(conn)
    # What was read is in it: its words after that are read.
    r.frame(_stream("Your report is ready. Open it from the list"))
    r.frame(_answer("All set: your [report](saved/r.docx) is ready to open from the files list."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert _said(soniox) == "Your report is ready. to open from the files list."
    # It isn't: only what streamed and wasn't read yet.
    r.frame(_frame("chat_message", role="user", content="And the other one?"))
    r.frame(_stream("The other one is ready too. Open it the same way"))
    r.frame(_answer("Done: the second document can be opened from your files as well."))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    assert soniox.texts()[-2:] == ["The other one is ready too.", "Open it the same way."] or \
        soniox.texts()[-1] == "The other one is ready too. Open it the same way."
    r.close()


async def test_a_sentence_repeated_in_the_stream_is_read_once(soniox):
    conn = FakeConn()
    r = _reader(conn)
    # The model wrote it, was asked again, and started with the same sentence.
    r.frame(_stream("The shop opens at nine tomorrow. "))
    r.frame(_frame("status", status="Calling LLM (model)..."))
    r.frame(_stream("The shop opens at nine tomorrow. Bring the receipt"))
    r.frame(_answer("The shop opens at nine tomorrow. Bring the receipt."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    assert _said(soniox) == "The shop opens at nine tomorrow. Bring the receipt."
    r.close()


async def test_the_same_message_twice_is_read_once_in_a_turn(soniox):
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_answer("The shop opens at nine."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    r.frame(_answer("The shop opens at nine."))
    await asyncio.sleep(0.1)
    assert soniox.texts() == ["The shop opens at nine."]
    # Another message in the turn is read; so is the same answer after the visitor writes again.
    r.frame(_answer("Saturdays it opens at ten."))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    r.frame(_frame("chat_message", role="user", content="And today?"))
    r.frame(_answer("The shop opens at nine."))
    await _until(lambda: ("fd_speech_end", 3) in conn.kinds())
    assert soniox.texts() == ["The shop opens at nine.", "Saturdays it opens at ten.",
                              "The shop opens at nine."]
    r.close()


async def test_a_page_reconnecting_mid_answer_doesnt_hear_the_start_again(soniox):
    heard = pv._Heard()
    first = FakeConn()
    r1 = _reader(first, heard=heard)
    r1.frame(_stream("One fine day. Two birds sang. Thr"))
    await _until(lambda: "Two birds sang." in _said(soniox))
    r1.close()  # the page's socket went; its next one reads on
    second = FakeConn()
    r2 = _reader(second, heard=heard)
    r2.frame(_stream(" Three cats slept. Four"))
    r2.frame(_answer("One fine day. Two birds sang. Three cats slept. Four dogs ran."))
    await _until(lambda: ("fd_speech_end", 1) in second.kinds())
    assert _said(soniox) == "One fine day. Two birds sang. Three cats slept. Four dogs ran."
    r2.close()


async def test_a_page_reconnecting_before_the_final_message_hears_nothing_again(soniox):
    heard = pv._Heard()
    r1 = _reader(FakeConn(), heard=heard)
    r1.frame(_stream("All done here. "))
    await _until(lambda: soniox.texts() == ["All done here."])
    r1.close()
    second = FakeConn()
    r2 = _reader(second, heard=heard)
    r2.frame(_answer("All done here."))
    r2.frame(_frame("status", status="ready", turn_end="t1"))
    await asyncio.sleep(0.1)
    assert soniox.texts() == ["All done here."] and second.frames == []
    r2.close()


async def test_a_new_reader_on_the_socket_counts_on(soniox):
    conn = FakeConn()
    r1 = _reader(conn)
    r1.frame(_answer("First."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    r1.close()  # reading off and on again: the page dropped answer 1 already
    r2 = _reader(conn)
    r2.frame(_answer("Second."))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    assert [f["id"] for f in conn.frames if f["type"] == "fd_speech"][-1] == 2
    r2.close()


async def test_a_sentence_while_the_socket_closes_is_still_read(monkeypatch):
    class SlowClose(FakeSoniox):
        closing = False

        async def close(self):
            self.closing = True
            await asyncio.sleep(0.2)
            self.closed = True

    sock = SlowClose()

    async def _open(key):
        return sock

    async def _key(db, owner):
        return "sk-owner"

    monkeypatch.setattr(pv, "_open_soniox", _open)
    monkeypatch.setattr(pv, "page_key", _key)
    monkeypatch.setattr(pv, "KEEPALIVE_S", 0.05)
    monkeypatch.setattr(pv, "IDLE_CLOSE_S", 0.05)
    conn = FakeConn()
    r = _reader(conn)
    r.frame(_answer("First."))
    await _until(lambda: ("fd_speech_end", 1) in conn.kinds())
    await _until(lambda: sock.closing)
    r.frame(_answer("Second."))
    await _until(lambda: ("fd_speech_end", 2) in conn.kinds())
    assert sock.texts() == ["First.", "Second."]
    r.close()


class Page(FakeConn):
    """One of a visitor's pages of a chat (visitor_push's list)."""

    def __init__(self, seen: bool = True):
        super().__init__()
        self.sub, self.lane, self.seen = "guest-1", "A", seen


async def test_one_page_of_a_visitor_reads_aloud(soniox):
    from captain_claw.flight_deck import visitor_push

    front, behind = Page(), Page(seen=False)
    db = FakeDB()
    for p in (front, behind):
        visitor_push.attach(p.sub, p)
    try:
        await pv.set_reading(front, db, {"type": "fd_voice", "read": True})
        assert front.reader is not None
        # A page behind turning reading on (a tab waking) doesn't take it.
        await pv.set_reading(behind, db, {"type": "fd_voice", "read": True})
        assert behind.reader is None and front.reader is not None
        # The visitor writes from it: it reads from now on, the other stops.
        await pv.set_reading(behind, db, {"type": "fd_voice", "stop": True})
        assert behind.reader is not None and front.reader is None
        for p in (front, behind):  # both pages get the answer; one reads it
            if p.reader is not None:
                p.reader.frame(_answer("Only once, please."))
        await _until(lambda: ("fd_speech_end", 1) in behind.kinds())
        assert soniox.texts() == ["Only once, please."] and front.frames == []
        # A page in front turning reading on takes it back.
        await pv.set_reading(front, db, {"type": "fd_voice", "read": True})
        assert front.reader is not None and behind.reader is None
        # Off there: nothing reads; a stop from a page not reading does nothing.
        await pv.set_reading(front, db, {"type": "fd_voice", "read": False})
        await pv.set_reading(front, db, {"type": "fd_voice", "stop": True})
        assert front.reader is None and behind.reader is None
        # Another visitor's page, or another lane, is apart.
        other = Page()
        other.lane = "B"
        visitor_push.attach(other.sub, other)
        await pv.set_reading(behind, db, {"type": "fd_voice", "stop": True})
        await pv.set_reading(other, db, {"type": "fd_voice", "read": True})
        assert behind.reader is not None and other.reader is not None
        visitor_push.detach(other.sub, other)
        pv._drop(other)
    finally:
        for p in (front, behind):
            visitor_push.detach(p.sub, p)
            pv._drop(p)


# ── Which key pays ────────────────────────────────────────────────────────


async def test_page_key_is_the_owners_own_or_an_admins_deck_key(monkeypatch):
    sources = {"own": ("sk-own", "own"), "shared": ("sk-team", "shared"), "none": ("", "")}
    pick = {"which": "own"}

    async def _resolve(owner):
        return sources[pick["which"]]

    monkeypatch.setattr(soniox_routes, "resolve_key", _resolve)

    class DB:
        role = "user"

        async def get_user_by_id(self, uid):
            return {"id": uid, "role": self.role}

    db = DB()
    assert await pv.page_key(db, "u1") == "sk-own"
    pick["which"] = "shared"
    assert await pv.page_key(db, "u1") == ""  # a creator's visitors don't spend the team's key
    db.role = "admin"
    assert await pv.page_key(db, "u1") == "sk-team"
    pick["which"] = "none"
    assert await pv.page_key(db, "u1") == ""


# ── Over the deck's routes ────────────────────────────────────────────────


@pytest.fixture
def keyed(monkeypatch):
    async def _key(db, owner):
        return "sk-owner"

    monkeypatch.setattr(pv, "page_key", _key)


class TestRoutes:
    async def test_page_and_owner_state(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["voice"] == {"on": False, "language": "en"}
            r = await _set(c, settings={"voice": {"on": True, "language": "hr", "voice": "Emma"}})
            assert r.status_code == 200 and r.json()["public"]["settings"]["voice"] == {
                "on": True, "language": "hr", "voice": "Emma"}
            # On, but no Soniox key: the page has no voice.
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["voice"] == {"on": False, "language": "hr"}
            st = (await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))).json()
            assert st["voice"]["ready"] is False and st["voice"]["own_key_needed"] is False
            assert "Emma" in st["voice"]["voices"]

            async def _key(db, owner):
                return "sk-owner"

            monkeypatch.setattr(pv, "page_key", _key)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["voice"] == {"on": True, "language": "hr"}
            r = await _set(c, settings={"voice": {"on": True, "language": "xx"}})
            assert r.status_code == 400

    async def test_voice_message(self, pdeck, keyed, monkeypatch):
        heard: list[dict] = []

        async def _transcribe(owner, audio, **kw):
            heard.append({"owner": owner, "size": len(audio), **kw})
            return "Koliko je sati?" if audio[:1] == b"x" else ""

        monkeypatch.setattr(pv, "transcribe", _transcribe)
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            url = f"/fd/public/a/{SLUG}/voice"
            hdr = {**_bearer(token), "Content-Type": "audio/webm;codecs=opus"}
            # Voice off: refused, nothing transcribed.
            r = await c.post(url, content=b"x" * 500, headers=hdr)
            assert r.status_code == 403 and heard == []
            await _set(c, settings={"voice": {"on": True, "language": "hr"}})
            r = await c.post(url, content=b"x" * 500, headers=hdr)
            assert r.status_code == 200 and r.json() == {"text": "Koliko je sati?"}
            assert heard[-1]["mime"] == "audio/webm" and heard[-1]["ext"] == "webm"
            assert heard[-1]["language"] == "hr" and heard[-1]["size"] == 500
            # Nothing heard, too short, not audio, too big, no token.
            assert (await c.post(url, content=b"y" * 500, headers=hdr)).json()["detail"]["code"] == "no_speech"
            assert (await c.post(url, content=b"x" * 10, headers=hdr)).status_code == 422
            r = await c.post(url, content=b"x" * 500, headers={**_bearer(token), "Content-Type": "text/plain"})
            assert r.status_code == 415
            big = b"x" * (pv.VOICE_MESSAGE_MAX_BYTES + 1)
            assert (await c.post(url, content=big, headers=hdr)).status_code == 413
            r = await c.post(url, content=b"x" * 500, headers={"Content-Type": "audio/webm"})
            assert r.status_code == 401
            # Paused: refused like everything else.
            await _set(c, paused=True)
            assert (await c.post(url, content=b"x" * 500, headers=hdr)).status_code == 503


class TestVisitorSocket:
    def test_answers_read_aloud_on_the_chat_socket(self, pws, monkeypatch):
        sock = FakeSoniox()

        async def _open(key):
            return sock

        async def _key(db, owner):
            return "sk-owner"

        monkeypatch.setattr(pv, "_open_soniox", _open)
        monkeypatch.setattr(pv, "page_key", _key)
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents",
                           json={"ref": REF, "settings": {"voice": {"on": True, "language": "de"}}},
                           headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            s.send_text(json.dumps({"type": "fd_voice", "read": True}))
            s.send_text(json.dumps({"type": "fd_ping"}))
            assert _recv_json(s)["type"] == "fd_pong"  # fd_voice was taken by then
            pws.agent.push(0, {"type": "response_stream", "text": "Guten Tag. Wie", "label": "conversation"})
            pws.agent.push(0, {"type": "chat_message", "role": "assistant", "content": "Guten Tag. Wie geht's?"})
            got: list[dict] = []
            while not any(f.get("type") == "fd_speech_end" for f in got):
                got.append(_recv_json(s))
            speech = [f for f in got if f["type"] == "fd_speech"]
            assert speech and speech[0]["id"] == 1 and speech[0]["pcm"] == PCM
            assert " ".join(sock.texts()) == "Guten Tag. Wie geht's?"
            assert sock.configs()[0]["language"] == "de"
            # The agent never hears about it.
            assert not any(f.get("type") == "fd_voice" for f in pws.agent.wait_frames(0))
            # Off: the next answer isn't read.
            s.send_text(json.dumps({"type": "fd_voice", "read": False}))
            s.send_text(json.dumps({"type": "fd_ping"}))
            assert _recv_json(s)["type"] == "fd_pong"
            n = len(sock.texts())
            pws.agent.push(0, {"type": "chat_message", "role": "assistant", "content": "Noch etwas."})
            assert _recv_json(s)["type"] == "chat_message"
            time.sleep(0.1)
            assert len(sock.texts()) == n
        finally:
            cm.__exit__(None, None, None)

    def test_two_pages_of_a_visitor_read_an_answer_once(self, pws, monkeypatch):
        sock = FakeSoniox()

        async def _open(key):
            return sock

        async def _key(db, owner):
            return "sk-owner"

        monkeypatch.setattr(pv, "_open_soniox", _open)
        monkeypatch.setattr(pv, "page_key", _key)
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents",
                           json={"ref": REF, "settings": {"voice": {"on": True, "language": "de"}}},
                           headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        token = _visitor_token(pws)
        cm1, s1, _ = _open_visitor(pws, token)
        cm2, s2, _ = _open_visitor(pws, token)
        try:
            for s in (s1, s2):  # both pages have reading on; the later one reads
                s.send_text(json.dumps({"type": "fd_voice", "read": True}))
                s.send_text(json.dumps({"type": "fd_ping"}))
                assert _recv_json(s)["type"] == "fd_pong"
            answer = {"type": "chat_message", "role": "assistant", "content": "Nur einmal, bitte."}
            for i in (0, 1):  # the agent sends the answer to both
                pws.agent.push(i, answer)
            got: list[dict] = []
            while not any(f.get("type") == "fd_speech_end" for f in got):
                got.append(_recv_json(s2))
            assert any(f["type"] == "fd_speech" for f in got)
            assert _recv_json(s1)["type"] == "chat_message"
            s1.send_text(json.dumps({"type": "fd_ping"}))
            assert _recv_json(s1)["type"] == "fd_pong"  # nothing read aloud on the first
            assert sock.texts() == ["Nur einmal, bitte."]
        finally:
            cm2.__exit__(None, None, None)
            cm1.__exit__(None, None, None)

    def test_reading_needs_the_page_voice_on(self, pws):
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            s.send_text(json.dumps({"type": "fd_voice", "read": True}))
            assert _recv_json(s) == {"type": "fd_speech_error", "code": "off", "message": pv.OFF_TEXT}
        finally:
            cm.__exit__(None, None, None)
