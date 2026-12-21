"""Captain for Mac's voice against a deck, end to end (hands plan H7d).

Starts the deck's own route for the Mac's spoken line (``mac_voice.py``) on a
spare port with a database of its own, and a stand-in for the speech service
beside it (it answers with silence, piece by piece and slowly, and keeps what
it was sent). Then runs a debug build's voice self-test against that deck
three times: with no key on the deck (the Mac's own voice must say the line),
with a key for the Mac's owner (the line must come back as sound, begin before
it is all made, and be let go of when it is stopped), and against a deck from
before the streamed voice (the line comes whole). The person's words go the
same three ways: made-up sound is sent to a stand-in for live transcription,
and where the deck can't listen the Mac's own side must get all of it.
Everything is played at volume 0: nothing is heard, no microphone is used,
nothing of the person's is read.

    swift build
    <repo>/.venv/bin/python captain-for-mac/checks/voice_check.py [path to the debug binary]

Exit code 0 when every check passes.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import socket
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
import websockets  # noqa: E402
from fastapi import APIRouter, FastAPI, Request, Response  # noqa: E402
from websockets.asyncio.server import serve as ws_serve  # noqa: E402

from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
from captain_claw.flight_deck import glasses_bridge as gb  # noqa: E402
from captain_claw.flight_deck import mac_voice as mv  # noqa: E402
from captain_claw.flight_deck import soniox_routes as sr  # noqa: E402
from captain_claw.flight_deck.auth import hash_token, new_pat, set_auth_db  # noqa: E402
from captain_claw.flight_deck.db import FlightDeckDB  # noqa: E402

CHECKS: list[dict] = []
KEY = "sk-check-0000000000000000"
# The stand-in hears a word per message; a message count no task here reaches breaks it off.
BREAKS_AT = 25
# The stand-in's line: so many pieces of a tenth of a second, so far apart.
PIECES, GAP = 12, 0.2


def check(name: str, ok: bool, note: str = "") -> bool:
    row = {"check": name, "ok": bool(ok)}
    if note:
        row["note"] = note
    CHECKS.append(row)
    return bool(ok)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def silence(seconds: float = 0.5) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return out.getvalue()


async def serve(app: FastAPI, port: int) -> tuple[uvicorn.Server, asyncio.Task]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    return server, task


async def selftest(binary: str, deck: str, token: str, expect: str, *more: str) -> dict:
    proc = await asyncio.create_subprocess_exec(
        binary, "--selftest-voice", "--deck", deck, "--token", token, "--expect", expect, *more,
        "-deckURL", deck, env={**os.environ, "CAPTAIN_FOR_MAC_TOKEN": token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"},
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    out, _ = await asyncio.wait_for(proc.communicate(), 240)
    try:
        report = json.loads(out.decode())
        # What each failed check saw, not only its name.
        report["failed"] = [f"{c['check']} [{c.get('note', '')}]" for c in report["checks"] if not c["ok"]]
        return report
    except ValueError:
        return {"ok": False, "failed": ["the self-test's report couldn't be read"], "checks": []}


async def main(binary: str) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="captain-voice-check-"))
    os.environ["FD_AUTH_ENABLED"] = "true"
    os.environ["CAPTAIN_CLAW_FD_HOME"] = str(tmp / "fd-home")
    for var in ("SONIOX_API_KEY", "SONIOX_API_BASE", "FD_LOCKDOWN"):
        os.environ.pop(var, None)
    db = FlightDeckDB(str(tmp / "fd.db"))
    await db.init()
    prev = fd_auth._db
    set_auth_db(db)
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES ('pat', 'pat@example.invalid', 'x', 'Pat', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()

    # The speech service, standing in: sound for whoever shows the key.
    sent: list[dict] = []
    speech = FastAPI()

    @speech.post("/tts")
    async def tts(request: Request) -> Response:
        body = await request.json()
        sent.append({"auth": request.headers.get("authorization", ""), **body})
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return Response(status_code=401, content=b'{"message": "bad key"}')
        return Response(content=silence(), media_type="audio/wav")

    # … and its realtime side: a line made slowly, until whoever asked hangs up.
    live: list[dict] = []

    async def realtime(ws) -> None:
        config, said = json.loads(await ws.recv()), json.loads(await ws.recv())
        row = {**config, "auth": ws.request.headers.get("authorization", ""), "text": said["text"], "pieces": 0, "gone": False}
        live.append(row)
        if row["auth"] != f"Bearer {KEY}":
            await ws.send(json.dumps({"error_code": 401, "error_message": "bad key"}))
            return
        try:
            for i in range(PIECES):
                if i:
                    await asyncio.sleep(GAP)
                await ws.send(json.dumps({"audio": base64.b64encode(b"\x00\x00" * 2400).decode()}))
                row["pieces"] += 1
            await ws.send(json.dumps({"audio_end": True}))
        except websockets.ConnectionClosed:
            row["gone"] = True

    # … and its live transcription: a word for each piece of sound, settled when the sound ends.
    heard: list[dict] = []

    async def listening(ws) -> None:
        row = {"auth": ws.request.headers.get("authorization", ""), "config": json.loads(await ws.recv()), "bytes": 0, "said": ""}
        heard.append(row)
        words: list[str] = []
        async for raw in ws:
            if raw == "":
                row["said"] = " ".join(words).capitalize() + "."
                await ws.send(json.dumps({"tokens": [{"text": row["said"], "is_final": True}]}))
                await ws.send(json.dumps({"tokens": [], "finished": True}))
                return
            row["bytes"] += len(raw)
            words.append(f"word{len(words) + 1}")
            if len(words) >= BREAKS_AT:
                await ws.send(json.dumps({"tokens": [], "error_code": 503, "error_message": "try again"}))
                return
            await ws.send(json.dumps({"tokens": [{"text": " ".join(words), "is_final": False}]}))

    speech_port, deck_port, old_port, live_port = free_port(), free_port(), free_port(), free_port()
    listen_port = free_port()
    listening_server = await ws_serve(listening, "127.0.0.1", listen_port)
    os.environ["SONIOX_STT_WS_URL"] = f"ws://127.0.0.1:{listen_port}"
    realtime_server = await ws_serve(realtime, "127.0.0.1", live_port)
    gb._SONIOX_TTS_WS_URL = f"ws://127.0.0.1:{live_port}"
    os.environ["SONIOX_TTS_URL"] = f"http://127.0.0.1:{speech_port}/tts"
    deck_app = FastAPI()
    deck_app.include_router(mv.router)
    # A deck from before the streamed voice and the ear. (A copy of the router without those routes: FastAPI may
    # include a router as one lazy entry, so taking routes out of the app afterwards can take out nothing.)
    before = APIRouter()
    before.routes.extend(r for r in mv.router.routes if not str(getattr(r, "path", "")).endswith(("/stream", "/listen/ws")))
    old_app = FastAPI()
    old_app.include_router(before)
    servers = [await serve(speech, speech_port), await serve(deck_app, deck_port), await serve(old_app, old_port)]
    deck, old_deck = f"http://127.0.0.1:{deck_port}", f"http://127.0.0.1:{old_port}"

    mac = new_pat()
    await db.create_pat("pat", hash_token(mac), "Desktop · Check Mac")
    browser = new_pat()
    await db.create_pat("pat", hash_token(browser), "Browser · Chrome on macOS")
    try:
        async with httpx.AsyncClient(base_url=deck, timeout=20) as client:
            r = await client.post("/fd/clip/speak", headers={"Authorization": f"Bearer {browser}"}, json={"text": "Done."})
            check("a browser's token isn't answered", r.status_code == 401 and not sent, str(r.status_code))

        # No key on the deck: the Mac's own voice.
        report = await selftest(binary, deck, mac, "mac")
        check("with no voice on the deck, the app's self-test passes and the Mac's own voice says the line",
              report.get("ok") is True, "; ".join(report.get("failed") or []))
        check("… and nothing was sent to the speech service", not sent and not live and not heard, str(len(sent) + len(live) + len(heard)))

        # A key for the Mac's owner: the deck's voice.
        await sr._write("pat", {sr._K_KEY: KEY, sr._K_META: json.dumps({"verified": True})})
        made_in = (PIECES - 1) * GAP
        report = await selftest(binary, deck, mac, "deck", "--made-in", str(made_in), "--hears")
        check("with a voice on the deck, the app's self-test passes and the line is played in the deck's voice",
              report.get("ok") is True, "; ".join(report.get("failed") or []))
        line = next((s for s in live if s.get("text") == "Saved. Two files changed."), None)
        check("the speech service got the line with the owner's key, and the line's language, and streamed all of it",
              line is not None and line["auth"] == f"Bearer {KEY}" and "api_key" not in line and line.get("language") == "en" and line["pieces"] == PIECES
              and not sent, json.dumps({k: v for k, v in (line or {}).items() if k != "auth"}))
        for _ in range(60):
            if live and live[-1]["gone"]:
                break
            await asyncio.sleep(0.05)
        check("a line stopped on the Mac is not made any further",
              live[-1]["text"] == "This one is stopped." and live[-1]["gone"] and live[-1]["pieces"] < PIECES,
              json.dumps({k: v for k, v in live[-1].items() if k != "auth"}))

        first = heard[0] if heard else {"config": {}, "auth": "", "bytes": 0}
        check("the person's words: heard with the owner's key, sent with the connection; the language as a hint; all of the sound",
              len(heard) == 3 and first["auth"] == f"Bearer {KEY}" and "api_key" not in first["config"]
              and first["config"].get("language_hints") == ["en"] and abs(first["bytes"] / 32000 - 1.1) < 0.1,
              f"{len(heard)} times, {first['bytes'] / 32000:.2f} s, {json.dumps(first['config'])}")

        # A deck from before: the line comes whole, and the Mac listens itself.
        asked = len(live)
        report = await selftest(binary, old_deck, mac, "deck")
        check("a deck that can't stream: the app's self-test passes, and the line is played in the deck's voice, sent whole",
              report.get("ok") is True and len(live) == asked and len(sent) == 1 and sent[0].get("audio_format") == "mp3"
              and sent[0]["auth"] == f"Bearer {KEY}", "; ".join(report.get("failed") or []))
        check("the app's own checks all ran", len(report.get("checks") or []) >= 40, str(len(report.get("checks") or [])))
    finally:
        for server, task in servers:
            server.should_exit = True
            await task
        realtime_server.close()
        listening_server.close()
        await db.close()
        set_auth_db(prev)

    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed, "checks": CHECKS}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    binary = sys.argv[1] if len(sys.argv) > 1 else str(here / ".build" / "debug" / "CaptainForMac")
    sys.exit(asyncio.run(main(binary)))
