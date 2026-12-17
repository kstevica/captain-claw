"""Captain for Mac's voice — a short line, spoken (hands plan H7d).

Captain for Mac says short lines aloud: what the agent is doing while it
works on a task the person asked by voice, how it ended, and that it waits
for their answer. The line is made on the Mac; this module turns it into
sound with the Soniox key the Mac's owner uses (their own, else the team's —
``soniox_routes``), so the Mac never holds a key.

The sound is streamed: each piece goes to the Mac as the speech service makes
it, so the voice begins before the line is finished. ``/speak`` (the whole
line as one file) is what copies of the app from before that ask for.

Only a Mac's own token (``Desktop · …``, still unrevoked) is answered, the
line is short (:data:`MAX_CHARS`), and a Mac may ask a limited number of
times a minute: the sound is paid for by its owner's key. With no key the
answer is a 404 and the Mac speaks with its own voice.

Routes (the Mac's token):

* ``GET  /fd/clip/voice``  — ``{"connected", "voices", "voice"}``
* ``POST /fd/clip/speak/stream`` — ``{"text", "language", "voice"}`` → raw
  sound in pieces (``audio/pcm``: 16-bit little-endian, mono, its rate in
  ``X-Audio-Rate``). The answer begins with the first piece: a refusal before
  it is an ordinary error.
* ``POST /fd/clip/speak``  — the same body → ``audio/mpeg``
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from captain_claw import soniox_api
from captain_claw.logging import get_logger
from captain_claw.soniox_api import SonioxError

log = get_logger(__name__)

router = APIRouter(prefix="/fd/clip", tags=["mac-voice"])

# A status, not a reading: two sentences at most on the Mac's side.
MAX_CHARS = 600
# Lines one Mac may have spoken in a minute (the app says one at a time).
PER_MINUTE = 40

_LANGUAGE = re.compile(r"^[a-z]{2,3}$")
_ASKED: dict[str, list[float]] = {}
# Lines being made right now (a task nobody holds may be collected mid-way).
_MAKING: set[asyncio.Task] = set()

NOT_A_MAC = "This Mac isn't connected to Flight Deck."
TOO_OFTEN = "Too many lines to speak in a minute. Try again in a moment."


class SayBody(BaseModel):
    text: str = ""
    language: str = ""
    voice: str = ""


async def _mac(request: Request) -> tuple[str, str]:
    """``(owner, token id)`` of the calling Mac; 401 for anything else."""
    from captain_claw.flight_deck.browser_clip import _bearer
    from captain_claw.flight_deck.mac_hands import _mac_token

    found = await _mac_token(_bearer(request))
    if found is None:
        raise HTTPException(status_code=401, detail=NOT_A_MAC)
    user, row = found
    return str(user["id"]), str(row["id"])


def _may_ask(token_id: str, now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    asked = [t for t in _ASKED.get(token_id, []) if now - t < 60.0]
    if len(asked) >= PER_MINUTE:
        _ASKED[token_id] = asked
        return False
    asked.append(now)
    _ASKED[token_id] = asked
    if len(_ASKED) > 2000:  # tokens long gone
        for key in [k for k, v in _ASKED.items() if not v or now - v[-1] > 60.0]:
            _ASKED.pop(key, None)
    return True


def line_of(text: str) -> str:
    """The line as it is spoken: one line of text, no control characters."""
    words = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in str(text or ""))
    return " ".join(words.split())


@router.get("/voice")
async def mac_voice(request: Request) -> dict[str, Any]:
    """Whether this Mac's owner has a voice on the deck, and the voices."""
    from captain_claw.flight_deck import soniox_routes

    owner, _ = await _mac(request)
    return {
        "connected": bool(await soniox_routes.key_for(owner)),
        "voices": soniox_api.all_voices(),
        "voice": soniox_api.DEFAULT_VOICE,
    }


async def _asked(request: Request, body: SayBody) -> tuple[str, str, str, str]:
    """``(owner, line, voice, language)`` of a line this Mac may have spoken now."""
    from captain_claw.flight_deck import soniox_routes

    owner, token_id = await _mac(request)
    text = line_of(body.text)
    if not text:
        raise HTTPException(status_code=422, detail="Nothing to say.")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=422, detail=f"That is too long to say ({len(text)} characters; {MAX_CHARS} at most).")
    if not await soniox_routes.key_for(owner):
        # Before the count: a Mac on a deck with no voice isn't using anything.
        raise HTTPException(status_code=404, detail=soniox_routes.NOT_CONNECTED)
    if not _may_ask(token_id):
        raise HTTPException(status_code=429, detail=TOO_OFTEN)
    language = body.language.strip().lower()
    return owner, text, soniox_api.voice_for(body.voice), language if _LANGUAGE.match(language) else ""


@router.post("/speak/stream")
async def mac_speak_stream(request: Request, body: SayBody) -> Response:
    """The line as sound while it is being made, with the Mac owner's key."""
    from captain_claw.flight_deck import soniox_routes

    owner, text, voice, language = await _asked(request, body)
    made: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

    # In a task of its own: when the Mac hangs up, the server cancels the answer over and over until
    # it is gone, and the speech service would be neither let go of properly nor the use noted.
    async def make() -> None:
        try:
            async for piece in soniox_routes.speak_stream_for(
                    owner, text, voice=voice, language=language, source="mac"):
                made.put_nowait(piece)
            made.put_nowait(None)
        except Exception as exc:  # noqa: BLE001 — told to the Mac, or the line ends there
            made.put_nowait(exc)

    making = asyncio.create_task(make())
    _MAKING.add(making)
    making.add_done_callback(_MAKING.discard)
    # The first piece before the answer: until then a failure can still be told as one.
    try:
        first = await made.get()
    except asyncio.CancelledError:
        making.cancel()
        raise
    if isinstance(first, Exception):
        raise soniox_routes.http_error(first) from None
    if not first:
        raise HTTPException(status_code=502, detail="The speech service sent no sound.")

    async def sound() -> AsyncIterator[bytes]:
        try:
            piece: bytes | Exception | None = first
            while isinstance(piece, bytes):
                yield piece
                piece = await made.get()
            if piece is not None:   # the Mac has heard the beginning: the line ends here
                log.warning("mac voice broke off: %s", piece)
        finally:
            making.cancel()         # the person stopped it: no more is made

    return StreamingResponse(sound(), media_type="audio/pcm", headers={
        "Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no",
        "X-Content-Type-Options": "nosniff", "X-Audio-Rate": str(soniox_routes.STREAM_RATE),
    })


@router.post("/speak")
async def mac_speak(request: Request, body: SayBody) -> Response:
    """The line as sound (mp3), made with the Mac owner's key."""
    from captain_claw.flight_deck import soniox_routes

    owner, text, voice, language = await _asked(request, body)
    try:
        audio = await soniox_routes.speak_for(
            owner, text, voice=voice, language=language, audio_format="mp3", source="mac",
        )
    except (soniox_routes.SonioxNotConnected, SonioxError) as exc:
        raise soniox_routes.http_error(exc) from None
    return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
