"""Captain for Mac's voice — a short line, spoken (hands plan H7d).

Captain for Mac says a short status aloud when a task the person asked by
voice ends or waits for their answer. The line is made on the Mac; this
module turns it into sound with the Soniox key the Mac's owner uses (their
own, else the team's — ``soniox_routes``), so the Mac never holds a key.

Only a Mac's own token (``Desktop · …``, still unrevoked) is answered, the
line is short (:data:`MAX_CHARS`), and a Mac may ask a limited number of
times a minute: the sound is paid for by its owner's key. With no key the
answer is a 404 and the Mac speaks with its own voice.

Routes (the Mac's token):

* ``GET  /fd/clip/voice``  — ``{"connected", "voices", "voice"}``
* ``POST /fd/clip/speak``  — ``{"text", "language", "voice"}`` → ``audio/mpeg``
"""

from __future__ import annotations

import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from captain_claw import soniox_api
from captain_claw.soniox_api import SonioxError

router = APIRouter(prefix="/fd/clip", tags=["mac-voice"])

# A status, not a reading: two sentences at most on the Mac's side.
MAX_CHARS = 600
# Lines one Mac may have spoken in a minute.
PER_MINUTE = 20

_LANGUAGE = re.compile(r"^[a-z]{2,3}$")
_ASKED: dict[str, list[float]] = {}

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


@router.post("/speak")
async def mac_speak(request: Request, body: SayBody) -> Response:
    """The line as sound (mp3), made with the Mac owner's key."""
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
    try:
        audio = await soniox_routes.speak_for(
            owner, text, voice=soniox_api.voice_for(body.voice),
            language=language if _LANGUAGE.match(language) else "",
            audio_format="mp3", source="mac",
        )
    except (soniox_routes.SonioxNotConnected, SonioxError) as exc:
        raise soniox_routes.http_error(exc) from None
    return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
