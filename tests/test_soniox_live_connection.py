"""Every live Soniox connection sends its key with the connection.

Soniox refuses, from 15 January 2027, a live connection whose key comes only in
the ``api_key`` field of the first message. A stand-in for its servers pins,
for each path that opens one:

* the key is in the ``Authorization`` header, and in no message;
* live transcription asks for the current model;
* a ``soniox`` SDK too old to send the header counts as no live transcription
  (voice is then recorded and transcribed whole), not as one that fails.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import re
import threading
import tomllib
import types
from pathlib import Path

import aiohttp
import pytest
from websockets.sync.server import serve

from captain_claw import soniox_client
from captain_claw.flight_deck import glasses_bridge as gb
from captain_claw.flight_deck import public_voice as pv
from captain_claw.tools import stt
from captain_claw.web import ws_stt

KEY = "stand-in-key"
PCM = b"\x01\x00" * 160

needs_sdk = pytest.mark.skipif(
    not stt._HAS_SONIOX, reason="needs the soniox package, 2.10 or newer (captain-claw[screen])")


class StandIn:
    """Soniox's live servers, as they are from 15 January 2027: a connection
    without the key in its header is let in, told 401, and closed."""

    def __init__(self) -> None:
        self.auth: list[str | None] = []
        self.texts: list[str] = []  # every text message, as sent
        self.audio = b""
        self._server = serve(self._talk, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self._server.socket.getsockname()[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._thread.join(5)

    def first(self) -> dict:
        return json.loads(self.texts[0])

    def _talk(self, ws) -> None:
        self.auth.append(ws.request.headers.get("Authorization"))
        self.texts.append(ws.recv())
        if self.auth[-1] != f"Bearer {KEY}":
            ws.send(json.dumps({"error_code": 401, "error_type": "unauthenticated",
                                "error_message": "Missing API key."}))
            return
        (self._speak if ws.request.path == "/tts" else self._transcribe)(ws)

    def _speak(self, ws) -> None:
        for raw in ws:
            self.texts.append(raw)
            msg = json.loads(raw)
            if msg.get("text_end"):
                sid = msg["stream_id"]
                ws.send(json.dumps({"stream_id": sid, "audio": base64.b64encode(PCM).decode()}))
                ws.send(json.dumps({"stream_id": sid, "terminated": True}))

    def _transcribe(self, ws) -> None:
        for raw in ws:
            if isinstance(raw, str):
                self.texts.append(raw)
            if not raw:  # an empty message: the sound is over
                break
            if isinstance(raw, bytes):
                self.audio += raw
        done = {"final_audio_proc_ms": 10, "total_audio_proc_ms": 10}
        ws.send(json.dumps({"tokens": [{"text": "Hello", "is_final": True, "confidence": 0.9},
                                       {"text": " there.", "is_final": True, "confidence": 0.9}], **done}))
        ws.send(json.dumps({"tokens": [], "finished": True, **done}))

    def check_key(self) -> None:
        """The key came once, with the connection."""
        assert self.auth == [f"Bearer {KEY}"]
        assert self.texts
        assert not any("api_key" in t or KEY in t for t in self.texts)


@pytest.fixture()
def soniox(monkeypatch):
    s = StandIn()
    for var in ("SONIOX_API_KEY", "SONIOX_TTS_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SONIOX_TTS_WS_URL", f"{s.url}/tts")
    monkeypatch.setattr(gb, "_SONIOX_TTS_WS_URL", f"{s.url}/tts")
    if stt._HAS_SONIOX:
        import soniox as sdk

        # Given, not left to the environment: SDK 2.10 doesn't read it there,
        # and would go to the real Soniox.
        monkeypatch.setattr(sdk, "SonioxClient",
                            functools.partial(sdk.SonioxClient, websocket_base_url=f"{s.url}/stt"))
    yield s
    s.close()


# ── text to speech ──────────────────────────────────────────────────


async def test_a_spoken_line(soniox):
    pieces = [p async for p in gb.soniox_tts_pcm("Hello.", language="en", voice="Emma", api_key=KEY)]
    assert b"".join(pieces) == PCM
    soniox.check_key()
    assert soniox.first()["voice"] == "Emma"


async def test_a_refused_key_is_said_as_one(soniox):
    with pytest.raises(gb.SonioxTTSError) as exc:
        async for _ in gb.soniox_tts_pcm("Hello.", api_key="another-key"):
            pass
    assert exc.value.status == 401


async def test_a_visitors_answer_read_aloud(soniox):
    frames: list[dict] = []

    async def send(frame):
        frames.append(frame)

    reader = pv.Reader(types.SimpleNamespace(closed=False, send=send), None, owner="o", ref="r",
                       slug="s", key=KEY, language="en", voice="Emma")
    sock = await pv._open_soniox(KEY)
    try:
        await reader._stream(sock, 1, "Hello.")
    finally:
        await sock.close()
    assert any(f["type"] == "fd_speech" for f in frames)
    soniox.check_key()


# ── speech to text ──────────────────────────────────────────────────


@needs_sdk
async def test_the_hotkeys_microphone(soniox, monkeypatch):
    stop = threading.Event()

    class Mic:
        def __init__(self, *, callback, **_kw):
            self.callback = callback

        def start(self):
            self.callback(types.SimpleNamespace(copy=lambda: types.SimpleNamespace(tobytes=lambda: PCM)),
                          160, None, None)
            threading.Timer(0.3, stop.set).start()

        def stop(self):
            pass

        close = stop

    monkeypatch.setattr(stt, "_HAS_AUDIO", True)
    monkeypatch.setattr(stt, "_sd", types.SimpleNamespace(InputStream=Mic), raising=False)
    text = await asyncio.to_thread(stt.realtime_stt_sync, KEY, stop, 16000, 5.0)
    assert text == "Hello there."
    assert soniox.audio == PCM
    soniox.check_key()
    assert soniox.first()["model"] == "stt-rt-v6"


@needs_sdk
async def test_the_browsers_microphone(soniox):
    class Page:
        closed = False

        def __init__(self):
            self.got: list[dict] = []

        async def send_json(self, data):
            self.got.append(data)

        async def __aiter__(self):
            yield types.SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=PCM)
            while not soniox.audio:
                await asyncio.sleep(0.01)
            yield types.SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data='{"type": "stop"}')

    page = Page()
    await asyncio.wait_for(ws_stt._handle_realtime(page, KEY), 10)
    await asyncio.sleep(0.05)
    assert page.got[-1] == {"type": "stt_final", "text": "Hello there."}
    soniox.check_key()
    assert soniox.first()["model"] == "stt-rt-v6"


@pytest.mark.parametrize(("version", "ok"), [
    ("", False), ("1.10.1", False), ("2.2.0", False), ("2.9.0", False),
    ("2.10.0", True), ("2.13.0", True), ("3.0.0", True),
])
def test_which_sdks_send_the_header(version, ok):
    assert stt._soniox_sdk_ok(version) is ok


async def test_an_old_sdk_is_no_live_transcription(monkeypatch):
    async def never(*_a, **_kw):
        raise AssertionError("no key is made for an SDK that can't use it")

    monkeypatch.setattr(stt, "_HAS_SONIOX", False)
    monkeypatch.setattr(stt, "_SONIOX_SDK", "2.2.0")
    monkeypatch.setattr(soniox_client, "available", never)
    assert await stt.soniox_realtime_key() == ""


def test_the_package_asks_for_an_sdk_that_does():
    root = Path(__file__).resolve().parents[1]
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    (least,) = re.findall(r"^soniox>=([\d.]+)$", "\n".join(extras["screen"]), re.M)
    assert stt._soniox_sdk_ok(least)
