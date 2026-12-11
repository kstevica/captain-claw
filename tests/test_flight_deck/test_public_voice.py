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


def _reader(conn: FakeConn, db: FakeDB | None = None) -> pv.Reader:
    return pv.Reader(conn, db or FakeDB(), owner="owner-1", ref=REF, slug="ana", key="sk-owner",
                     language="hr", voice="Emma")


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

    def test_reading_needs_the_page_voice_on(self, pws):
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            s.send_text(json.dumps({"type": "fd_voice", "read": True}))
            assert _recv_json(s) == {"type": "fd_speech_error", "code": "off", "message": pv.OFF_TEXT}
        finally:
            cm.__exit__(None, None, None)
