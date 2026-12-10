"""A public agent's own Telegram bot: its page's visitors, in Telegram.

A creator makes a bot with @BotFather and gives its token to their public
page (Public page → Telegram; public_telegram_routes). Flight Deck is the only
reader of that bot: one long poll per page (the agent never sees the token,
and a bot token in the deck's database doesn't keep the agent awake —
agent_idle only exempts agents with a bot in their own config).

Each Telegram account that writes to the bot is one visitor of the page, with
everything a visitor of the page has (visitor_turn.run_visitor_turn): a code
of their own (made for them when the page gives new visitors codes, else the
one they send), its daily limits and the creator's visitor pot, the line, the
page's pause, hold and take-down, their own private conversation (chat A, the
same one the page shows them), their memory notes and scheduled tasks. The
link Telegram account → code lives in ``public_telegram_users`` and goes with
the code.

Commands: /start (the page's welcome and its starters; ``/start <code>`` signs
in with a code from a link), /new, /code (their code and the page's link, to
go on in a browser), /delete then /delete_now (their data, as the page's
"Delete my data"), /help. Private chats only; groups get nothing.

One visitor, every door: the page's menu (the bubble's too) has "Continue in
Telegram", a one-time ``t.me/<bot>?start=web_…`` link (make_link) that puts
the Telegram account on the visitor's own code: the same chat A, so the agent,
the page and Telegram all hold one conversation. Back the other way, /code
gives the page's link with the code in it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.flight_deck import telegram_shared as ts
from captain_claw.logging import get_logger

log = get_logger(__name__)

LANE = "A"                      # the visitor's first chat, as their page opens it
POLL_TIMEOUT = 25
NOTICE_EVERY = 600.0            # one refusal notice per kind per person every 10 min
QUEUE_MAX = 5                   # messages waiting behind a running turn, per person
TYPING_EVERY = 4.5
FILE_IN_MAX = 20 * 1024 * 1024  # the Bot API's download limit
FILE_OUT_MAX = 50 * 1024 * 1024  # and its upload limit
FILES_OUT_MAX = 10
CODE_TRIES = ((5, 60.0), (20, 3600.0))   # codes typed per person: a minute, an hour
FILE_NAME_MAX = 120

COMMANDS = (("start", "Start, or show the welcome again"),
            ("new", "Start a new conversation"),
            ("code", "Your access code, to go on in a browser"),
            ("delete", "Delete everything this agent keeps about you"),
            ("help", "What this bot does"))
# Only on pages whose owner turned check-ins on (public_checkins): in /help
# then, never in the bot's menu (set once, whatever the page does later).
CHECKIN_COMMANDS = (("quiet", "Stop the agent writing to you first"),
                    ("checkins", "Let the agent write to you first again"))

TEXT_NEEDS_CODE = "This agent needs an access code. Send yours here, or ask whoever gave you this bot for one."
TEXT_BAD_CODE = "That code doesn't work here. Check it and send it again."
TEXT_TOO_MANY = "Too many tries. Wait a little, then send your code again."
TEXT_SIGNED_IN = "You're in. Ask me anything."
TEXT_MEDIA = "I can read text, photos and documents. Voice notes, videos and stickers don't reach me yet."
TEXT_NO_FILES = "This agent doesn't take files. Send your question as text."
TEXT_FILE_KIND = ("I can't take that kind of file. Send a PDF, Word, Excel, PowerPoint, text or "
                  "CSV file, or a picture.")
TEXT_FILE_BIG = "That file is over 20 MB, the most Telegram lets a bot fetch."
TEXT_FILE_FAILED = "I couldn't take that file. Try sending it again."
TEXT_QUEUED = "I'm still on your earlier message. I'll get to this one next."
TEXT_QUEUE_FULL = "Hold on — I'm still working through your earlier messages. Send this one again in a bit."
TEXT_NO_ANSWER = "No answer came back. Try asking again."
TEXT_NEW = "Started a new conversation."
TEXT_DELETE_ASK = ("This deletes everything this agent keeps about you: your conversations, files, "
                   "tables, memory notes and scheduled tasks, and your access code with them. It can't "
                   "be undone. To go ahead, send /delete_now")
TEXT_DELETED = "Done. Everything this agent kept about you is deleted. Write again any time to start over."
TEXT_NOTHING_TO_DELETE = "This agent keeps nothing about you."
TEXT_NO_CODE = "You don't have a code here yet. Ask me something first, or send the code you were given."
TEXT_CODE_UNKNOWN = "Your code can't be shown again here. It still works on this bot."
TEXT_LINKED = ("You're on Telegram now, in the same conversation as on the web page: ask me "
               "anything here and I'll pick up where we left off.")
TEXT_LINK_OLD = "Your earlier conversation on this bot stays with your old code: {code} (send it here to go back)."
TEXT_LINK_STALE = ("That link has expired or was already used. Open the page again and tap "
                   "\"Continue in Telegram\" for a new one.")

LINK_PREFIX = "web_"          # /start web_… : a one-time link from the visitor's page
LINK_TTL = 15 * 60.0
LINKS_MAX = 5000


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


# ── The page's setting (public_agents.telegram) ──────────────────────────


def load(raw: object) -> dict:
    """The page's Telegram setting, its token still sealed: ``{token, bot_id,
    bot_username, bot_name, base, at, by}``; ``{}`` without a bot."""
    try:
        value = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except ValueError:
        return {}
    if not isinstance(value, dict) or not value.get("token"):
        return {}
    return {"token": str(value.get("token") or ""), "bot_id": str(value.get("bot_id") or ""),
            "bot_username": str(value.get("bot_username") or ""),
            "bot_name": str(value.get("bot_name") or ""), "base": str(value.get("base") or ""),
            "hint": str(value.get("hint") or ""),
            "at": str(value.get("at") or ""), "by": str(value.get("by") or "")}


def sealed_setting(token: str, me: dict, *, base: str, by: str) -> str:
    """The JSON stored for a bot ``token`` Telegram knows as ``me`` (getMe).
    Raises fd_crypto.CryptoUnavailable rather than store the token in clear."""
    from captain_claw.flight_deck import fd_crypto

    return json.dumps({
        "token": fd_crypto.seal_text(token), "bot_id": str(me.get("id") or ""),
        "bot_username": str(me.get("username") or ""), "bot_name": str(me.get("first_name") or ""),
        "hint": ts.token_hint(token), "base": base, "at": _now_iso(), "by": by,
    }, ensure_ascii=True)


def token_of(cfg: dict) -> str:
    """The bot token, opened; "" when there is none or this deck can't open it."""
    stored = cfg.get("token") or ""
    if not stored:
        return ""
    try:
        from captain_claw.flight_deck import fd_crypto

        if not fd_crypto.is_sealed(stored):
            return ""  # sealed_setting writes nothing else
        return fd_crypto.open_text(stored) or ""
    except Exception:  # noqa: BLE001
        return ""


def page_base(cfg: dict) -> str:
    """The deck's address as visitors reach it, for links in messages."""
    from captain_claw.flight_deck.public_file_shares import _public_base

    return _public_base() or str(cfg.get("base") or "").rstrip("/")


async def view(db, row: dict) -> dict:
    """The owner's view of the page's bot (never its token)."""
    cfg = load(row.get("telegram"))
    ref = str(row["agent_ref"])
    state, error = status(ref)
    username = cfg.get("bot_username") or ""
    return {
        "connected": bool(cfg),
        "bot_username": username,
        "bot_name": cfg.get("bot_name") or "",
        "token_hint": cfg.get("hint") or ("····" if cfg else ""),
        "link": f"https://t.me/{username}" if cfg and username else "",
        "status": state if cfg else "stopped",
        "error": error if cfg else "",
        "visitors": await db.count_public_telegram_users(ref),
    }


# ── Telegram, outward (one per bot; tests swap it) ───────────────────────


class _Out:
    """What Flight Deck sends through a page's bot."""

    def __init__(self, token: str):
        from captain_claw.telegram_bridge import TelegramBridge

        self.token = token
        self.bridge = TelegramBridge(token, api_base_url=ts.api_base())

    async def text(self, chat_id: str, text: str, *, starters: list[str] | None = None) -> None:
        if starters:
            from captain_claw.telegram_bridge import _md_to_telegram_html

            markup = {"keyboard": [[{"text": s}] for s in starters], "resize_keyboard": True,
                      "is_persistent": False}
            payload = {"chat_id": int(chat_id), "text": _md_to_telegram_html(text)[:4000],
                       "parse_mode": "HTML", "disable_web_page_preview": True, "reply_markup": markup}
            data = await ts.call(self.token, "sendMessage", payload)
            if not data.get("ok"):
                payload.pop("parse_mode", None)
                payload["text"] = text[:4000]
                await ts.call(self.token, "sendMessage", payload)
            return
        await self.bridge.send_message(int(chat_id), text)

    async def typing(self, chat_id: str) -> None:
        await self.bridge.send_chat_action(int(chat_id), "typing")

    async def document(self, chat_id: str, name: str, blob: bytes) -> None:
        r = await ts._http().post(f"{ts.api_base()}/bot{self.token}/sendDocument",
                                  data={"chat_id": str(int(chat_id))},
                                  files={"document": (name, blob, "application/octet-stream")},
                                  timeout=120)
        r.raise_for_status()

    async def fetch(self, file_id: str) -> bytes:
        """A file someone sent the bot (getFile, then its bytes)."""
        data = await ts.call(self.token, "getFile", {"file_id": file_id})
        path = (data.get("result") or {}).get("file_path") if data.get("ok") else ""
        if not path:
            raise RuntimeError(str(data.get("description") or "getFile failed"))
        r = await ts._http().get(f"{ts.api_base()}/file/bot{self.token}/{path}", timeout=120)
        r.raise_for_status()
        return r.content

    async def close(self) -> None:
        try:
            await self.bridge.close()
        except Exception:  # noqa: BLE001
            pass


def _make_out(token: str) -> _Out:
    return _Out(token)


async def setup_bot(token: str) -> None:
    """A newly connected bot: no webhook in the way of polling, and the
    commands in its menu. Best effort."""
    try:
        await ts.call(token, "deleteWebhook", {"drop_pending_updates": False})
        await ts.call(token, "setMyCommands", {"commands": [
            {"command": c, "description": d} for c, d in COMMANDS]})
    except Exception:  # noqa: BLE001
        pass


# ── The agent's side (tests swap these) ──────────────────────────────────


async def _run_turn(db, guest, row, rec, code, content, *, new: bool = False):
    from captain_claw.flight_deck.visitor_turn import run_visitor_turn

    return await run_visitor_turn(db, guest, row, rec, code, LANE, content, new=new)


def _speaking(guest: dict) -> dict:
    return {**guest, "display_name": pa.guest_display_name(guest)}


async def _awake_record(rec: sharing.AgentRecord) -> sharing.AgentRecord:
    """The agent's record once it answers (woken first when it sleeps: a file
    goes to its port before the turn would wake it)."""
    if rec.running or rec.runtime != "process":
        return rec
    from captain_claw.flight_deck import agent_idle

    await agent_idle.wake(rec.slug)
    fresh = await asyncio.to_thread(sharing.resolve_agent_record, rec.ref)
    return fresh or rec


async def _upload(db, guest: dict, rec, name: str, blob: bytes) -> str:
    from captain_claw.flight_deck.shared_workspace_routes import _json

    resp = await sw.call_agent(
        db, _speaking(guest), rec, "POST", "/api/speaker/files/upload", lane=LANE,
        files={"file": (name, blob, "application/octet-stream")}, timeout=sw.AGENT_TRANSFER_TIMEOUT_S)
    item = _json(resp)
    fid = item.get("id") if isinstance(item, dict) else None
    if not sw.valid_file_id(fid):
        raise RuntimeError("the agent didn't take it")
    return str(fid)


async def _download(db, guest: dict, rec, fid: str) -> bytes:
    resp = await sw.call_agent(db, _speaking(guest), rec, "GET", "/api/speaker/files/raw",
                               lane=LANE, params={"id": fid}, timeout=sw.AGENT_TRANSFER_TIMEOUT_S)
    return resp.content


# ── Pollers ──────────────────────────────────────────────────────────────


@dataclass
class _Poller:
    ref: str
    token: str
    out: Any
    task: asyncio.Task | None = None
    running: bool = False
    error: str = ""
    last_ok_at: str = ""


@dataclass
class _Person:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiting: int = 0


_POLLERS: dict[str, _Poller] = {}
_PEOPLE: dict[tuple[str, str], _Person] = {}
_NOTICES: dict[tuple[str, str, str], float] = {}
_TRIES: dict[tuple[str, str], deque] = {}
_TASKS: set[asyncio.Task] = set()


def status(ref: str) -> tuple[str, str]:
    """``(running | stopped | error, the error's words)`` for the page's bot."""
    p = _POLLERS.get(ref)
    if p is None or p.task is None or p.task.done():
        return "stopped", ""
    if p.error:
        return "error", p.error
    return "running", ""


async def start_all(db) -> None:
    """Every page's bot, at Flight Deck's start. Never raises."""
    if not pa.public_active():
        return
    try:
        rows = await db.list_public_agents_with_telegram()
    except Exception as exc:  # noqa: BLE001
        log.warning("Public agents' Telegram bots not started", error=type(exc).__name__)
        return
    for row in rows:
        try:
            await restart(db, str(row["agent_ref"]), row=row)
        except Exception as exc:  # noqa: BLE001
            log.warning("A public agent's Telegram bot not started", error=type(exc).__name__)


async def stop_all() -> None:
    for ref in list(_POLLERS):
        await stop(ref)


async def stop(ref: str) -> None:
    p = _POLLERS.pop(ref, None)
    if p is None:
        return
    if p.task is not None and not p.task.done():
        p.task.cancel()
        try:
            await p.task
        except (asyncio.CancelledError, Exception):
            pass
    close = getattr(p.out, "close", None)
    if close is not None:
        try:
            await close()
        except Exception:  # noqa: BLE001
            pass


async def restart(db, ref: str, *, row: dict | None = None) -> None:
    """(Re)start the page's bot as its setting says now; stopped without one,
    and while the page is private or taken down (a paused page's bot runs and
    answers that it's paused)."""
    await stop(ref)
    if row is None:
        row = await db.get_public_agent(ref)
    if not row or not row.get("enabled") or pa.taken_down(row):
        return
    cfg = load(row.get("telegram"))
    token = token_of(cfg) if cfg else ""
    if not token or not pa.public_active():
        return
    p = _Poller(ref=ref, token=token, out=_make_out(token))
    _POLLERS[ref] = p
    p.task = asyncio.create_task(_poll_loop(db, p))


async def _poll_loop(db, p: _Poller) -> None:
    offset: int | None = None
    backoff = 2.0
    p.running = True
    url = f"{ts.api_base()}/bot{p.token}/getUpdates"
    try:
        while True:
            try:
                params: dict[str, Any] = {"timeout": POLL_TIMEOUT,
                                          "allowed_updates": json.dumps(["message"])}
                if offset is not None:
                    params["offset"] = offset
                r = await ts._http().get(url, params=params, timeout=POLL_TIMEOUT + 15)
                if r.status_code == 409:
                    p.error = ("Another program is reading this bot's messages (or a webhook is set "
                               "on it). Give this page a bot nothing else uses.")
                    await asyncio.sleep(30)
                    continue
                if r.status_code in (401, 404):
                    p.error = "Telegram no longer accepts this bot's token. Connect the bot again."
                    await asyncio.sleep(120)
                    continue
                r.raise_for_status()
                data = r.json()
                for update in data.get("result") or []:
                    if not isinstance(update, dict):
                        continue
                    offset = max(offset or 0, int(update.get("update_id", 0)) + 1)
                    _dispatch(db, p, update)
                p.error = ""
                p.last_ok_at = _now_iso()
                backoff = 2.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                p.error = f"Can't reach Telegram ({type(exc).__name__})"
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
    finally:
        p.running = False


def _dispatch(db, p: _Poller, update: dict) -> None:
    """One update into its sender's queue: their messages one at a time, in order."""
    msg = update.get("message")
    if not isinstance(msg, dict):
        return
    chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
    sender = msg.get("from") if isinstance(msg.get("from"), dict) else {}
    if chat.get("type") != "private" or sender.get("is_bot") or not sender.get("id"):
        return
    key = (p.ref, str(sender["id"]))
    person = _PEOPLE.setdefault(key, _Person())
    if person.waiting > QUEUE_MAX:
        _spawn(_safe_send(p.out, str(chat.get("id")), TEXT_QUEUE_FULL))
        return
    if person.lock.locked():
        _spawn(_notice(p, str(chat.get("id")), str(sender["id"]), "queued", TEXT_QUEUED, every=60.0))
    person.waiting += 1

    async def run() -> None:
        try:
            async with person.lock:
                await handle_message(db, p.ref, p.out, msg)
        except Exception as exc:  # noqa: BLE001
            log.warning("Public agent's Telegram message not handled", error=type(exc).__name__)
        finally:
            person.waiting -= 1
            if not person.waiting and not person.lock.locked():
                _PEOPLE.pop(key, None)

    _spawn(run())


def _spawn(coro) -> None:
    task = asyncio.ensure_future(coro)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


async def _safe_send(out, chat_id: str, text: str, **kw) -> None:
    try:
        await out.text(chat_id, text, **kw)
    except Exception as exc:  # noqa: BLE001
        log.debug("Public agent's Telegram message not sent", error=type(exc).__name__)


async def _notice(p_or_out, chat_id: str, user: str, kind: str, text: str, *,
                  ref: str = "", every: float = NOTICE_EVERY) -> None:
    """A notice to a sender, at most every ``every`` seconds per kind."""
    out = getattr(p_or_out, "out", p_or_out)
    ref = ref or getattr(p_or_out, "ref", "")
    key = (ref, user, kind)
    now = time.monotonic()
    if now - _NOTICES.get(key, -every) < every:
        return
    _NOTICES[key] = now
    if len(_NOTICES) > 5000:
        _NOTICES.clear()
    await _safe_send(out, chat_id, text)


def _may_try_code(ref: str, user: str) -> bool:
    now = time.monotonic()
    tries = _TRIES.setdefault((ref, user), deque())
    while tries and now - tries[0] > CODE_TRIES[-1][1]:
        tries.popleft()
    for limit, window in CODE_TRIES:
        if sum(1 for t in tries if now - t <= window) >= limit:
            return False
    tries.append(now)
    if len(_TRIES) > 5000:
        _TRIES.clear()
    return True


# ── One message ──────────────────────────────────────────────────────────

_COMMAND_RE = re.compile(r"^/([A-Za-z_]+)(?:@[A-Za-z0-9_]+)?(?:\s+(.*))?$", re.DOTALL)


# ── One-time links from the page: "Continue in Telegram" ────────────────

_LINKS: dict[str, tuple[str, str, float]] = {}   # token → (page ref, code id, until)


def bot_for_page(row: dict) -> str:
    """The page's bot's username when it answers now (its link works), else ""."""
    cfg = load(row.get("telegram"))
    username = str(cfg.get("bot_username") or "")
    if not username or status(str(row["agent_ref"]))[0] != "running":
        return ""
    return username


def make_link(ref: str, code_id: str) -> str:
    """A one-time ``/start`` argument that puts a Telegram account on code
    ``code_id`` of page ``ref``; good for LINK_TTL."""
    now = time.monotonic()
    for token in [t for t, (_r, _c, until) in _LINKS.items() if until <= now]:
        _LINKS.pop(token, None)
    while len(_LINKS) >= LINKS_MAX:
        _LINKS.pop(next(iter(_LINKS)))
    token = LINK_PREFIX + secrets.token_urlsafe(18)
    _LINKS[token] = (ref, code_id, now + LINK_TTL)
    return token


def take_link(ref: str, token: str) -> str:
    """The code id behind a link made for page ``ref`` (used up now); "" when
    it is unknown, used, expired or another page's."""
    found = _LINKS.pop(token, None)
    if found is None:
        return ""
    link_ref, code_id, until = found
    if link_ref != ref:
        _LINKS[token] = found   # not this bot's to use up
        return ""
    return code_id if until > time.monotonic() else ""


async def _link_from_web(db, row: dict, rec, tg_user: str, chat_id: str, token: str,
                         had: dict | None) -> str:
    """``/start web_…``: the Telegram account joins the visitor of the page
    that made the link. What to tell them."""
    ref = str(row["agent_ref"])
    code_id = take_link(ref, token)
    if not code_id:
        return TEXT_LINK_STALE
    try:
        _guest, _row, _rec, code = await pa._check_code(db, await db.get_public_code(code_id), row, rec)
    except pa.GuestRefused as exc:
        return exc.reason
    await db.add_public_telegram_user(ref, tg_user, chat_id, str(code["id"]))
    text = TEXT_LINKED
    if had is not None and str(had.get("id")) != str(code["id"]):
        old = pa.open_code(had.get("code_enc") or "")
        if old:
            text = f"{text}\n\n{TEXT_LINK_OLD.format(code=old)}"
    log.info("A Telegram account joined a web visitor", agent=rec.slug)
    return text


def _command(text: str) -> tuple[str, str]:
    m = _COMMAND_RE.match(text.strip())
    return (m.group(1).lower(), (m.group(2) or "").strip()) if m else ("", "")


async def _visitor(db, row: dict, rec, tg_user: str) -> tuple[dict | None, dict | None, str]:
    """``(guest, code, why not)`` of the Telegram account on this page: its
    link, still good; a link whose code stopped working is let go (why: the
    page's words for it)."""
    ref = str(row["agent_ref"])
    link = await db.get_public_telegram_user(ref, tg_user)
    if link is None:
        return None, None, ""
    try:
        guest, _row, _rec, code = await pa._check_code(
            db, await db.get_public_code(str(link["code_id"])), row, rec)
    except pa.GuestRefused as exc:
        await db.delete_public_telegram_user(ref, tg_user)
        return None, None, exc.reason
    return guest, code, ""


async def _new_visitor(db, row: dict, rec, tg_user: str, chat_id: str,
                       name: str) -> tuple[dict, dict]:
    """A code of their own for a new Telegram account, as the page's Start
    makes one; HTTPException when the page can't make one now."""
    from captain_claw.flight_deck.public_agent_routes import _new_auto_code

    auto = pa.load_auto(row.get("auto_codes"))
    _code, made = await _new_auto_code(db, row, auto, kind="person",
                                       messages=auto["messages_per_day"], tokens=auto["tokens_per_day"])
    guest, _row, _rec, stored = await pa._check_code(db, await db.get_public_code(made["id"]), row, rec)
    try:
        clean = pa.clean_name(name)
    except ValueError:
        clean = ""
    if clean:
        await db.set_guest_name(str(guest["id"]), clean)
        guest = {**guest, "display_name": clean}
    try:
        await db.update_public_code(str(stored["id"]), str(row["owner_id"]),
                                    label=pa.one_line(f"Telegram · {clean}" if clean else "Telegram",
                                                      pa.LABEL_MAX))
    except Exception:  # noqa: BLE001 — a label only
        pass
    await db.add_public_telegram_user(str(row["agent_ref"]), tg_user, chat_id, str(stored["id"]))
    log.info("A Telegram visitor got a code", agent=rec.slug)
    return guest, stored


async def _redeem(db, row: dict, rec, tg_user: str, chat_id: str, raw: str) -> tuple[dict, dict]:
    """The visitor behind a code they sent; GuestRefused otherwise."""
    guest, _row, _rec, code = await pa.redeem(db, str(row["slug"]), raw)
    await db.add_public_telegram_user(str(row["agent_ref"]), tg_user, chat_id, str(code["id"]))
    return guest, code


def _welcome(row: dict, rec) -> tuple[str, list[str]]:
    view = pa.page_view(row, rec)
    title = view["title"]
    text = view.get("welcome") or f"Hi! I'm {title}. Ask me anything."
    if view.get("tagline") and not view.get("welcome"):
        text = f"{text}\n\n{view['tagline']}"
    return text, [s for s in view.get("starters") or [] if s][:pa.MAX_STARTERS]


def _help(row: dict, rec) -> str:
    title = pa.page_view(row, rec)["title"]
    lines = [f"This is {title}. Write anything and it answers here."]
    if pa.page_view(row, rec).get("files"):
        lines.append("You can send photos and documents too.")
    lines.append("")
    lines += [f"/{c} — {d}" for c, d in COMMANDS]
    from captain_claw.flight_deck import public_checkins

    if public_checkins.page_settings(row)["on"]:
        lines += [f"/{c} — {d}" for c, d in CHECKIN_COMMANDS]
    return "\n".join(lines)


def _attachment(msg: dict) -> tuple[str, str, int] | None:
    """``(file id, file name, size)`` of a photo or document in *msg*."""
    photos = msg.get("photo")
    if isinstance(photos, list) and photos:
        best = max((p for p in photos if isinstance(p, dict)),
                   key=lambda p: int(p.get("file_size") or 0), default=None)
        if best and best.get("file_id"):
            return str(best["file_id"]), f"photo-{msg.get('message_id') or int(time.time())}.jpg", \
                int(best.get("file_size") or 0)
    doc = msg.get("document")
    if isinstance(doc, dict) and doc.get("file_id"):
        name = os.path.basename(str(doc.get("file_name") or "")).strip() or "document"
        return str(doc["file_id"]), name[-FILE_NAME_MAX:], int(doc.get("file_size") or 0)
    return None


_OTHER_MEDIA = ("voice", "audio", "video", "video_note", "sticker", "animation", "location",
                "contact", "poll", "dice", "venue")


async def handle_message(db, ref: str, out, msg: dict) -> None:
    """One private message to page ``ref``'s bot, answered there."""
    chat_id = str((msg.get("chat") or {}).get("id") or "")
    sender = msg.get("from") or {}
    tg_user = str(sender.get("id") or "")
    if not chat_id or not tg_user:
        return
    text = str(msg.get("text") or msg.get("caption") or "")
    if not pa.public_active():
        return
    row = await db.get_public_agent(ref)
    if row is None or not load(row.get("telegram")):
        return
    try:
        row, rec = await pa.resolve_public(db, str(row["slug"]))
    except pa.GuestRefused as exc:
        await _notice(out, chat_id, tg_user, exc.code, exc.reason, ref=ref)
        return
    cmd, arg = _command(text) if text.startswith("/") else ("", "")
    if cmd == "help":
        await _safe_send(out, chat_id, _help(row, rec))
        return

    guest, code, lost = await _visitor(db, row, rec, tg_user)
    if lost:
        await _safe_send(out, chat_id, lost.rstrip(".") + ".")
    auto = pa.load_auto(row.get("auto_codes"))

    if cmd == "start":
        if arg.startswith(LINK_PREFIX):
            if not _may_try_code(ref, tg_user):
                await _safe_send(out, chat_id, TEXT_TOO_MANY)
                return
            await _safe_send(out, chat_id, await _link_from_web(db, row, rec, tg_user, chat_id, arg, code))
            return
        if arg and pa.normalize_code(arg):
            if not _may_try_code(ref, tg_user):
                await _safe_send(out, chat_id, TEXT_TOO_MANY)
                return
            try:
                guest, code = await _redeem(db, row, rec, tg_user, chat_id, arg)
            except pa.GuestRefused as exc:
                await _safe_send(out, chat_id, exc.reason)
                return
        welcome, starters = _welcome(row, rec)
        if guest is None and not auto["on"]:
            welcome = f"{welcome}\n\n{TEXT_NEEDS_CODE}"
            starters = []
        await _safe_send(out, chat_id, welcome, starters=starters)
        return

    if (guest is None or code is None) and cmd in ("code", "delete", "delete_now", "quiet", "checkins"):
        # Nothing of theirs yet: no code is made just to show or delete it.
        await _safe_send(out, chat_id, TEXT_NO_CODE if cmd == "code" else TEXT_NOTHING_TO_DELETE)
        return

    if guest is None or code is None:
        if auto["on"]:
            try:
                guest, code = await _new_visitor(db, row, rec, tg_user, chat_id,
                                                 str(sender.get("first_name") or ""))
            except HTTPException as exc:
                detail = exc.detail if isinstance(exc.detail, dict) else {}
                await _notice(out, chat_id, tg_user, "no_code",
                              str(detail.get("message") or pa.DOOR_CLOSED_REASON), ref=ref)
                return
            except pa.GuestRefused as exc:
                await _notice(out, chat_id, tg_user, exc.code, exc.reason, ref=ref)
                return
        else:
            raw = arg if cmd else text
            if raw and pa.normalize_code(raw.strip()):
                if not _may_try_code(ref, tg_user):
                    await _safe_send(out, chat_id, TEXT_TOO_MANY)
                    return
                try:
                    await _redeem(db, row, rec, tg_user, chat_id, raw.strip())
                except pa.GuestRefused as exc:
                    await _safe_send(out, chat_id, TEXT_BAD_CODE if exc.code == "bad_code" else exc.reason)
                    return
                await _safe_send(out, chat_id, TEXT_SIGNED_IN)
                return
            await _notice(out, chat_id, tg_user, "needs_code", TEXT_NEEDS_CODE, ref=ref, every=60.0)
            return

    if cmd == "code":
        await _safe_send(out, chat_id, _code_text(row, code))
        return
    if cmd == "delete":
        await _safe_send(out, chat_id, TEXT_DELETE_ASK)
        return
    if cmd in ("quiet", "checkins"):
        from captain_claw.flight_deck import public_checkins

        await _safe_send(out, chat_id, await public_checkins.telegram_command(
            db, row, rec, guest, off=cmd == "quiet"))
        return
    if cmd == "delete_now":
        from captain_claw.flight_deck.public_agent_routes import forget_visitor

        await forget_visitor(db, code, row, str(row["slug"]))
        await db.delete_public_telegram_user(ref, tg_user)
        await _safe_send(out, chat_id, TEXT_DELETED)
        return

    new = cmd == "new"
    content = arg if new else text
    attachment = _attachment(msg)
    if attachment is not None:
        line = await _take_file(db, out, chat_id, guest, row, rec, attachment)
        if line is None:
            return
        content = f"{content}\n\n{line}".strip() if content else line
    elif not content and not new:
        if any(msg.get(k) for k in _OTHER_MEDIA):
            await _safe_send(out, chat_id, TEXT_MEDIA)
        return

    await db.touch_public_code(str(code["id"]))
    result = await _with_typing(out, chat_id, _run_turn(db, guest, row, rec, code, content, new=new))
    await _answer(db, out, chat_id, guest, rec, result, new=new and not content)


async def _take_file(db, out, chat_id: str, guest: dict, row: dict, rec,
                     attachment: tuple[str, str, int]) -> str | None:
    """A photo or document into the visitor's own folder on the agent: the
    line that tells the agent where; None (and the visitor told) otherwise."""
    if not pa.page_view(row, rec).get("files"):
        await _safe_send(out, chat_id, TEXT_NO_FILES)
        return None
    fid, name, size = attachment
    if not name.lower().endswith(sw.MEMBER_UPLOAD_EXTENSIONS):
        await _safe_send(out, chat_id, TEXT_FILE_KIND)
        return None
    if size > FILE_IN_MAX:
        await _safe_send(out, chat_id, TEXT_FILE_BIG)
        return None
    try:
        blob = await out.fetch(fid)
        if len(blob) > sw.MEMBER_UPLOAD_MAX_BYTES:
            await _safe_send(out, chat_id, TEXT_FILE_BIG)
            return None
        saved = await _upload(db, guest, await _awake_record(rec), name, blob)
    except Exception as exc:  # noqa: BLE001
        log.info("A Telegram visitor's file wasn't taken", error=type(exc).__name__)
        await _safe_send(out, chat_id, TEXT_FILE_FAILED)
        return None
    return f"[Attached file: {name} → saved/{saved}]"


async def _with_typing(out, chat_id: str, work):
    """``work`` awaited while Telegram shows the bot typing."""
    async def type_once() -> None:
        try:
            await out.typing(chat_id)
        except Exception:  # noqa: BLE001
            pass

    async def typing() -> None:
        while True:
            await asyncio.sleep(TYPING_EVERY)
            await type_once()

    await type_once()
    beat = asyncio.ensure_future(typing())
    try:
        return await work
    finally:
        beat.cancel()


async def _answer(db, out, chat_id: str, guest: dict, rec, result, *, new: bool = False) -> None:
    if new and not result.error:
        await _safe_send(out, chat_id, TEXT_NEW)
        return
    if result.reply:
        await _safe_send(out, chat_id, result.reply)
    elif result.error:
        await _safe_send(out, chat_id, result.error)
    elif not result.files:
        await _safe_send(out, chat_id, TEXT_NO_ANSWER)
    if result.files:
        await _send_files(db, out, chat_id, guest, rec, result.files)


async def _send_files(db, out, chat_id: str, guest: dict, rec, files: list[str]) -> None:
    fresh = await asyncio.to_thread(sharing.resolve_agent_record, rec.ref) or rec
    for fid in files[:FILES_OUT_MAX]:
        name = fid.rsplit("/", 1)[-1] or "file"
        try:
            blob = await _download(db, guest, fresh, fid)
            if not blob or len(blob) > FILE_OUT_MAX:
                continue
            await out.document(chat_id, name, blob)
        except Exception as exc:  # noqa: BLE001
            log.info("A file wasn't sent to a Telegram visitor", error=type(exc).__name__)


def _code_text(row: dict, code: dict) -> str:
    raw = pa.open_code(code.get("code_enc") or "")
    if not raw:
        return TEXT_CODE_UNKNOWN
    cfg = load(row.get("telegram"))
    base = page_base(cfg)
    lines = [f"Your access code: {raw}"]
    if base:
        lines.append(f"Go on in a browser: {base}/a/{row['slug']}#c={raw}")
    lines.append("Keep it to yourself: anyone with it can read your conversations here.")
    return "\n".join(lines)


# ── A visitor's scheduled task (public_schedules) ────────────────────────


async def deliver(db, ref: str, code_id: str, text: str, *, title: str = "") -> int:
    """A scheduled task's reply, to the Telegram accounts speaking as the
    visitor of ``code_id`` on page ``ref``'s bot: how many it reached. Never raises."""
    try:
        if not text or not pa.public_active():
            return 0
        row = await db.get_public_agent(ref)
        if row is None or not row.get("enabled") or pa.closed(row):
            return 0
        links = await db.public_telegram_users_of_code(ref, code_id)
        if not links:
            return 0
        p = _POLLERS.get(ref)
        out = p.out if p is not None else None
        if out is None:
            token = token_of(load(row.get("telegram")))
            if not token:
                return 0
            out = _make_out(token)
        body = f"⏰ {title}\n\n{text}" if title else text
        sent = 0
        for link in links:
            try:
                await out.text(str(link["chat_id"]), body)
                sent += 1
            except Exception as exc:  # noqa: BLE001
                log.info("A scheduled reply wasn't sent to Telegram", error=type(exc).__name__)
        if p is None:
            close = getattr(out, "close", None)
            if close is not None:
                await close()
        return sent
    except Exception as exc:  # noqa: BLE001
        log.info("Scheduled reply to Telegram skipped", error=type(exc).__name__)
        return 0
