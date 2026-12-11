"""Voice on a public page (Soniox): the agent's replies read aloud to the
visitor as they stream, and the visitor's voice messages turned into text.

Its owner turns it on in the page's settings (``voice``: on, the main
language, the voice) when they have a Soniox key visitors may use
(:func:`page_key`: their own; the deck's or the team's only for an admin's
page). Visitors pay nothing; each use is logged on the owner's Soniox usage.

Reading aloud (:class:`Reader`) runs on Flight Deck, never in the browser:
the visitor's chat socket asks for it (``fd_voice``), and Flight Deck speaks
what the agent sends that visitor — never text the browser sends — so the
owner's key reads only the agent's own answers. Each sentence goes to
Soniox's realtime TTS the moment it is complete (one short stream per batch
on one socket kept for the visitor), and its audio goes to the visitor in
``fd_speech`` frames (base64 ``pcm_s16le``, mono, :data:`SAMPLE_RATE` Hz)
as Soniox makes it: the first sentence plays while the model still writes
the rest. ``fd_speech_end`` closes an answer; ``fd_speech_error`` says
reading stopped (``code`` ``off`` when its owner turned voice off).

A voice message is recorded in the browser and sent whole
(``POST /fd/public/a/<slug>/voice``); :func:`transcribe` turns it into the
text the page then sends as the visitor's message.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from collections import deque

from captain_claw import soniox_api
from captain_claw.logging import get_logger

log = get_logger(__name__)

# Soniox TTS's languages (any voice speaks any of them); speech-to-text takes
# the page's language as a hint and still hears the others.
LANGUAGES: dict[str, str] = {
    "af": "Afrikaans", "sq": "Albanian", "ar": "Arabic", "az": "Azerbaijani", "eu": "Basque",
    "be": "Belarusian", "bn": "Bengali", "bs": "Bosnian", "bg": "Bulgarian", "ca": "Catalan",
    "zh": "Chinese", "hr": "Croatian", "cs": "Czech", "da": "Danish", "nl": "Dutch",
    "en": "English", "et": "Estonian", "fi": "Finnish", "fr": "French", "gl": "Galician",
    "de": "German", "el": "Greek", "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi",
    "hu": "Hungarian", "is": "Icelandic", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "kn": "Kannada", "kk": "Kazakh", "ko": "Korean", "lv": "Latvian", "lt": "Lithuanian",
    "mk": "Macedonian", "ms": "Malay", "ml": "Malayalam", "mr": "Marathi", "no": "Norwegian",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "pa": "Punjabi", "ro": "Romanian",
    "ru": "Russian", "sr": "Serbian", "sk": "Slovak", "sl": "Slovenian", "es": "Spanish",
    "su": "Sundanese", "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog", "ta": "Tamil",
    "te": "Telugu", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "uz": "Uzbek", "vi": "Vietnamese", "cy": "Welsh",
}
DEFAULT_LANGUAGE = "en"

SAMPLE_RATE = 24000
AUDIO_FORMAT = "pcm_s16le"
DEFAULT_TTS_WS_URL = "wss://tts-rt.soniox.com/tts-websocket"
# Of one answer, read aloud at most this much (a few minutes of speech).
SPOKEN_MAX = 4000
# One stream's text: the sentences that waited while the one before was made.
STREAM_TEXT_MAX = 1500
# The Soniox socket between answers: a keep-alive this often, closed when idle this long.
KEEPALIVE_S = 20.0
IDLE_CLOSE_S = 60.0
# How long one stream may take to finish (its audio is a few seconds of speech).
STREAM_TIMEOUT_S = 30.0

# A voice message: what Flight Deck takes (a couple of minutes of speech).
VOICE_MESSAGE_MAX_BYTES = 4 * 1024 * 1024
VOICE_MESSAGE_MAX_S = 120
VOICE_MIMES = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
               "audio/aac": "aac", "audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
               "audio/flac": "flac"}

OFF_TEXT = "Reading aloud isn't on for this page."
BUSY_TEXT = "Couldn't read this answer aloud right now."
# The LLM calls whose streamed text is the answer to the visitor (Agent._stream_label).
_ANSWER_LABELS = {"conversation", "user_turn"}


# ── The page's setting ────────────────────────────────────────────────────


def clean_voice(value: object) -> dict:
    """``{on, language, voice}``, validated: ValueError when it isn't that
    shape, the language isn't one Soniox speaks or the voice isn't one of its."""
    if not isinstance(value, dict):
        raise ValueError("Invalid voice settings")
    on = value.get("on", False)
    if not isinstance(on, bool):
        raise ValueError("Invalid voice settings")
    language = str(value.get("language") or DEFAULT_LANGUAGE).strip().lower()
    if language not in LANGUAGES:
        raise ValueError("Pick one of the listed languages")
    wanted = str(value.get("voice") or "").strip()
    voice = soniox_api.voice_for(wanted) if wanted else soniox_api.DEFAULT_VOICE
    if not voice:
        raise ValueError("Pick one of the listed voices")
    return {"on": on, "language": language, "voice": voice}


def load_voice(settings: dict) -> dict:
    """The page's voice as stored, off and the defaults when absent or bad."""
    raw = settings.get("voice") if isinstance(settings, dict) else None
    try:
        return clean_voice(raw) if isinstance(raw, dict) else clean_voice({})
    except ValueError:
        return {"on": False, "language": DEFAULT_LANGUAGE, "voice": soniox_api.DEFAULT_VOICE}


def options() -> dict:
    """What the owner's settings offer: the languages (code, name) and voices
    (all, and by accent)."""
    return {"languages": [{"code": c, "name": n} for c, n in sorted(LANGUAGES.items(), key=lambda x: x[1])],
            "voices": soniox_api.all_voices(), "default_voice": soniox_api.DEFAULT_VOICE,
            "voice_groups": [{"accent": k, "voices": list(v)} for k, v in soniox_api.VOICES.items()]}


async def page_key(db, owner_id: str) -> str:
    """The Soniox key a page of *owner_id*'s uses for its visitors, or "":
    their own; the deck's (team key, server key) only when they're an admin —
    a creator's visitors don't spend the deck's."""
    from captain_claw.flight_deck import creators, soniox_routes

    key, source = await soniox_routes.resolve_key(owner_id)
    if not key or source == "own":
        return key
    try:
        owner = await db.get_user_by_id(owner_id)
    except Exception:  # noqa: BLE001 — fail closed: not the deck's key
        owner = None
    return key if creators.is_admin(owner) else ""


async def page_voice(db, row: dict) -> dict:
    """What the visitor's page shows: ``{on, language}`` — on when its owner
    turned voice on and has a key for it."""
    from captain_claw.flight_deck import public_agents as pa

    voice = load_voice(pa.load_settings(row.get("settings")))
    on = voice["on"] and bool(await page_key(db, str(row.get("owner_id") or "")))
    return {"on": on, "language": voice["language"]}


# ── Text as it should be read aloud ───────────────────────────────────────

_THINK_TAGS = "think|thinking|reasoning|reflection|inner_monologue|scratchpad"
_THINK_BLOCK = re.compile(rf"<({_THINK_TAGS})>[\s\S]*?</\1>", re.I)
_THINK_OPEN = re.compile(rf"<({_THINK_TAGS})>[\s\S]*$", re.I)
_INTERNAL = re.compile(r"\[INTERNAL CONTEXT[\s\S]*?\[END INTERNAL CONTEXT\]\s*", re.I)
_INTERNAL_OPEN = re.compile(r"\[INTERNAL CONTEXT[\s\S]*$", re.I)
_FENCE = re.compile(r"```[\s\S]*?```")
_FENCE_OPEN = re.compile(r"```[\s\S]*$")
_TAILS = re.compile(r"\n---\n(?:\U0001F4A1|\U0001F514).*$|\nSUGGESTED NEXT STEPS[\s\S]*$", re.S | re.I)
# A path on the agent's server: only its file name is said.
_PATH = re.compile(r"(?:[\w.~-]+/)+([\w-][\w.-]*\.[A-Za-z0-9]{1,6})\b")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_MD_MARKS = re.compile(r"(\*\*|__|`+|~~|^#{1,6}\s*|^>\s*)", re.MULTILINE)
_MD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_MD_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", re.MULTILINE)
# A sentence's end as the answer streams: . ! ? … before whitespace (so "3.5"
# and "e.g." hold), a CJK stop, or a line break.
_SENTENCE_END = re.compile(r"[.!?…](?=\s)|[。！？]|\n")


def visible(text: str) -> str:
    """What the page shows of an answer, as far as speech cares: no thinking,
    internal context, code blocks or trailing next-steps/rating blocks (an
    unclosed one hides the rest: it may still be streaming)."""
    out = _THINK_OPEN.sub("", _THINK_BLOCK.sub("", str(text or "")))
    out = _INTERNAL_OPEN.sub("", _INTERNAL.sub("", out))
    out = _FENCE_OPEN.sub("", _FENCE.sub("", out))
    return _TAILS.sub("", out)


def speakable(text: str) -> str:
    """A piece of an answer as it is read aloud: markdown marks, links and
    URLs out, a server path as its file name, list items as sentences."""
    out = _MD_LINK.sub(r"\1", str(text or ""))
    out = _URL.sub("", out)
    out = _PATH.sub(r"\1", out)
    out = _MD_TABLE_RULE.sub("", out)
    out = _MD_MARKS.sub("", out)
    out = _MD_BULLET.sub("", out)
    # A table row: its cells in a row, like a list.
    out = "\n".join(", ".join(c.strip() for c in ln.strip().strip("|").split("|") if c.strip())
                    if "|" in ln else ln for ln in out.splitlines())
    out = out.replace("*", "")
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    out = " ".join(ln if ln[-1] in ".!?:;,…。！？" else ln + "." for ln in lines)
    return re.sub(r"\s{2,}", " ", out).strip()


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ── Reading aloud ─────────────────────────────────────────────────────────


def tts_ws_url() -> str:
    return (os.environ.get("SONIOX_TTS_WS_URL") or "").strip() or DEFAULT_TTS_WS_URL


async def _open_soniox(key: str):
    """A socket to Soniox's realtime TTS, the key in its header (tests swap this)."""
    import websockets

    return await websockets.connect(
        tts_ws_url(), additional_headers={"Authorization": f"Bearer {key}"},
        max_size=4 * 1024 * 1024, ping_interval=20, ping_timeout=10, open_timeout=10)


class Reader:
    """Reads one visitor's answers aloud on their chat socket ``conn``: fed
    every frame the agent sends them (:meth:`frame`), it hands each complete
    sentence of an answer to a worker that streams it through Soniox and
    sends the audio on. Text written before a tool call is forgotten (it
    wasn't the answer); the final message's text that wasn't read yet is
    read last."""

    def __init__(self, conn, db, *, owner: str, ref: str, slug: str, key: str,
                 language: str, voice: str) -> None:
        self.conn, self.db = conn, db
        self.owner, self.ref, self.slug = owner, ref, slug
        self.key, self.language, self.voice = key, language, voice
        # ("text" | "end", answer, text) for the worker, in order.
        self.items: deque[tuple[str, int, str]] = deque()
        self.wake = asyncio.Event()
        self.worker: asyncio.Task | None = None
        self.closed = False
        self.answer = 0          # the answer being read (frames carry it)
        self.active = False      # an answer has started and not ended
        self.raw = ""            # its text as streamed since the last tool call
        self.upto = 0            # characters of visible(raw) handed to the voice
        self.spoken = 0          # characters of this answer read aloud
        self.stopped = 0         # answers up to this one aren't read on
        self.failed = 0          # this answer failed: the rest of it isn't read

    # ── fed from the relay (agent_sharing_routes._agent_to_client) ──

    def frame(self, text: str) -> None:
        """A frame the agent sent the visitor (already as they get it)."""
        if self.closed or not any(t in text for t in (
                '"response_stream"', '"chat_message"', '"thinking"', '"turn_end"')):
            return
        try:
            data = json.loads(text)
        except ValueError:
            return
        if not isinstance(data, dict) or data.get("replay"):
            return
        kind = data.get("type")
        if kind == "response_stream":
            if str(data.get("label") or "conversation") in _ANSWER_LABELS:
                self.raw += str(data.get("text") or "")
                self._advance()
        elif kind == "thinking":
            tool = str(data.get("tool") or "")
            if tool and tool != "progress" and data.get("phase") != "done":
                self.raw, self.upto = "", 0  # what came before a tool call wasn't the answer
        elif kind == "chat_message":
            if data.get("role") == "assistant" and not (
                    data.get("automation_lane") or data.get("notification") is True
                    or data.get("proactive") is True or data.get("checkin")):
                self._finish(str(data.get("content") or ""))
        elif data.get("turn_end") and self.active:
            self._finish(None)  # no final message (stopped, an error): what streamed is all

    def stop(self) -> None:
        """The visitor stopped the reading (or sent a new message): the answer
        being read goes no further, nor what of it is still to stream."""
        self.stopped = self.answer
        self.items.clear()

    def close(self) -> None:
        self.closed = True
        self.stop()
        if self.worker is not None and not self.worker.done():
            self.worker.cancel()

    # ── sentences ──

    def _advance(self) -> None:
        shown = visible(self.raw)
        while True:
            m = _SENTENCE_END.search(shown, self.upto)
            if not m:
                return
            piece, self.upto = shown[self.upto:m.end()], m.end()
            self._say(piece)

    def _finish(self, content: str | None) -> None:
        if content is not None:
            final = visible(content)
            read = visible(self.raw)[:self.upto]
            tail = final[len(read):] if final.startswith(read) else final[_common_prefix(final, read):]
        else:
            tail = visible(self.raw)[self.upto:]
        if tail.strip():
            self._say(tail)
        if self.active:
            self._put(("end", self.answer, ""))
        self.raw, self.upto, self.active = "", 0, False

    def _say(self, piece: str) -> None:
        text = speakable(piece)
        if not text:
            return
        if not self.active:
            self.answer += 1
            self.active, self.spoken = True, 0
        if self.answer <= self.stopped or self.answer == self.failed:
            return
        room = SPOKEN_MAX - self.spoken
        if room <= 0:
            return
        if len(text) > room:
            text = text[:room].rsplit(" ", 1)[0] + "…"
        self.spoken += len(text)
        self._put(("text", self.answer, text))

    def _put(self, item: tuple[str, int, str]) -> None:
        if self.closed:
            return
        self.items.append(item)
        self.wake.set()
        if self.worker is None or self.worker.done():
            self.worker = asyncio.get_running_loop().create_task(self._work())

    async def _next(self) -> tuple[str, int, str] | None:
        """The next item, or None after :data:`KEEPALIVE_S` without one."""
        if not self.items:
            self.wake.clear()
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=KEEPALIVE_S)
            except TimeoutError:
                return None
        return self.items.popleft() if self.items else None

    # ── the worker: one Soniox socket, a stream per batch ──

    async def _send(self, frame: dict) -> None:
        if self.conn.closed:
            self.close()
            return
        try:
            await self.conn.send(frame)
        except Exception:  # noqa: BLE001 — the browser is gone
            self.close()

    async def _work(self) -> None:
        sock = None
        checked = 0
        idle = 0.0
        try:
            while not self.closed:
                item = await self._next()
                if item is None:
                    idle += KEEPALIVE_S
                    if sock is None or idle >= IDLE_CLOSE_S:
                        return
                    await sock.send(json.dumps({"keep_alive": True}))
                    continue
                idle = 0.0
                kind, answer, text = item
                if answer <= self.stopped or answer == self.failed:
                    continue
                if kind == "end":
                    await self._send({"type": "fd_speech_end", "id": answer})
                    continue
                if answer != checked:  # each answer: still on, with the page's voice now
                    checked = answer
                    if not await self._refresh():
                        await self._send({"type": "fd_speech_error", "id": answer, "code": "off",
                                          "message": OFF_TEXT})
                        self.close()
                        return
                text, ends = self._batch(answer, text)
                try:
                    if sock is None:
                        sock = await _open_soniox(self.key)
                    await self._stream(sock, answer, text)
                except Exception as exc:  # noqa: BLE001 — this answer goes unread
                    log.info("A visitor's answer wasn't read aloud", error=type(exc).__name__)
                    self.failed = answer
                    await self._send({"type": "fd_speech_error", "id": answer, "message": BUSY_TEXT})
                    if sock is not None:
                        await _quiet_close(sock)
                    sock = None
                    continue
                for end in ends:
                    await self._send({"type": "fd_speech_end", "id": end})
        except asyncio.CancelledError:
            pass
        finally:
            if sock is not None:
                await _quiet_close(sock)

    def _batch(self, answer: int, text: str) -> tuple[str, list[int]]:
        """``text`` and the sentences of the same answer that waited behind
        it, up to :data:`STREAM_TEXT_MAX`; the answers whose end came with them."""
        parts, ends = [text], []
        size = len(text)
        while self.items and size < STREAM_TEXT_MAX:
            kind, other, more = self.items[0]
            if other != answer:
                break
            self.items.popleft()
            if kind == "end":
                ends.append(other)
                break
            parts.append(more)
            size += len(more) + 1
        return " ".join(parts), ends

    async def _refresh(self) -> bool:
        """The page still has voice on and a key: its language, voice and key now."""
        from captain_claw.flight_deck import public_agents as pa

        try:
            row = await self.db.get_public_agent(self.ref)
        except Exception:  # noqa: BLE001 — keep what it had
            return True
        if row is None or not row.get("enabled") or pa.closed(row):
            return False
        voice = load_voice(pa.load_settings(row.get("settings")))
        key = await page_key(self.db, str(row.get("owner_id") or "")) if voice["on"] else ""
        if not key:
            return False
        self.key, self.language, self.voice = key, voice["language"], voice["voice"]
        return True

    async def _stream(self, sock, answer: int, text: str) -> None:
        """One Soniox stream: *text*, its audio to the visitor as it comes."""
        from captain_claw.flight_deck import soniox_routes

        sid = f"v{answer}-{secrets.token_hex(3)}"
        await sock.send(json.dumps({
            "stream_id": sid,
            "model": os.environ.get("SONIOX_TTS_MODEL", "").strip() or soniox_api.TTS_MODEL,
            "language": self.language, "voice": self.voice,
            "audio_format": AUDIO_FORMAT, "sample_rate": SAMPLE_RATE,
            "client_reference_id": f"captain-claw:public:{self.slug}"[:256],
        }))
        await sock.send(json.dumps({"stream_id": sid, "text": text, "text_end": True}))
        t0 = time.monotonic()
        ok, status, cancelled = False, 0, False
        try:
            while True:
                raw = await asyncio.wait_for(sock.recv(), timeout=STREAM_TIMEOUT_S)
                msg = json.loads(raw if isinstance(raw, str) else bytes(raw).decode("utf-8", "replace"))
                if not isinstance(msg, dict) or msg.get("stream_id") not in (None, sid):
                    continue
                if msg.get("error_code") or msg.get("error_type"):
                    status = int(msg.get("error_code") or 0) if str(msg.get("error_code") or "").isdigit() else 0
                    if status in (401, 403):
                        await soniox_routes.mark_refused(self.owner)
                    raise soniox_api.SonioxError(status, str(msg.get("error_message") or "Soniox refused"))
                if msg.get("audio") and not cancelled:
                    if answer <= self.stopped or self.closed:
                        cancelled = True  # stopped mid-stream: Soniox stops too
                        await sock.send(json.dumps({"stream_id": sid, "cancel": True}))
                    else:
                        await self._send({"type": "fd_speech", "id": answer, "pcm": msg["audio"],
                                          "rate": SAMPLE_RATE})
                if msg.get("terminated"):
                    ok, status = True, 200
                    return
        finally:
            await soniox_routes.log_use(
                self.owner, kind="tts", source="public", agent=self.slug, chars=len(text),
                ok=ok, status=status, latency_ms=int((time.monotonic() - t0) * 1000))


async def _quiet_close(sock) -> None:
    try:
        await sock.close()
    except Exception:  # noqa: BLE001
        pass


async def set_reading(conn, db, data: dict) -> None:
    """A visitor's ``fd_voice`` frame: ``read`` turns reading their answers
    aloud on or off, ``stop`` stops the answer being read now."""
    from captain_claw.flight_deck import public_agents as pa

    read = data.get("read")
    if read is False:
        if conn.reader is not None:
            conn.reader.close()
            conn.reader = None
        return
    if data.get("stop") is True and conn.reader is not None:
        conn.reader.stop()
    if read is not True or conn.reader is not None:
        return
    row = await db.get_public_agent(conn.ref)
    voice = load_voice(pa.load_settings((row or {}).get("settings")))
    key = await page_key(db, str(row.get("owner_id") or "")) if row and voice["on"] else ""
    if not key:
        await conn.send({"type": "fd_speech_error", "code": "off", "message": OFF_TEXT})
        return
    conn.reader = Reader(conn, db, owner=str(row["owner_id"]), ref=conn.ref, slug=str(row["slug"]),
                         key=key, language=voice["language"], voice=voice["voice"])


# ── Voice messages ────────────────────────────────────────────────────────


def voice_mime(content_type: str) -> tuple[str, str]:
    """``(mime, extension)`` of a recording the page sent, or ``("", "")``."""
    mime = str(content_type or "").split(";", 1)[0].strip().lower()
    ext = VOICE_MIMES.get(mime, "")
    return (mime, ext) if ext else ("", "")


async def transcribe(owner: str, audio: bytes, *, mime: str, ext: str, language: str,
                     slug: str) -> str:
    """The visitor's words in *audio*, "" when nothing was heard. Raises
    :class:`soniox_api.SonioxError` / ``SonioxNotConnected``."""
    from captain_claw.flight_deck import soniox_routes

    out = await soniox_routes.transcribe_for(
        owner, audio, mime=mime, filename=f"voice.{ext}", language_hints=[language],
        language_identification=True, poll_max=240, poll_every=0.25, source="public", agent=slug)
    return out.text.strip()
