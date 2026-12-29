"""Away mode: the Mac's (and the PC's) questions reach the person where they are.

At the Mac, a question ("Let Scout use Mail?", "Scout wants to press Send")
is a window that only a click of the real mouse answers. With away mode on —
a switch on the Mac, turned on only there — the Mac also sends the question
here (``{"type": "ask"}`` on its socket), and Flight Deck puts it to the
person: the question dialog in their Flight Deck pages, their bell, and, when
their Telegram is linked to the deck's bot, a message with buttons. The first
answer counts; it goes back to the Mac as ``{"type": "answer"}``.

What this relay is not: a way for Flight Deck to allow anything. The Mac
decides what an answer from away can be (an app "only now" or "not now";
something that can't be taken back "once" or "don't"; either of them for the
next 30 minutes or always, when the Mac offers that for this very question and
says what it covers), whether away mode is on, whether the question is still
open, and which request of the agent's the answer is for; an answer it didn't
ask for is dropped there. What a longer yes covers, how long it holds and
taking it back are the Mac's too: nothing of it is kept here. Here the same is
checked on the way:

* the answers a question may carry (:func:`offered`), and that the question
  came from the answering person's own Mac;
* who answers: the signed-in person in their pages, or their own linked
  Telegram chat. On a deck without sign-in a page can't tell the person from
  anything else on the machine, so there the question is carried by Telegram
  alone (and not at all when Telegram isn't linked);
* the asking agent doesn't answer for the person: when it goes on to work
  the person's browser, its open questions are taken back first
  (:func:`agent_acted`) — the Mac does the same for its own steps.

A turn that didn't start in a chat at a computer — a chat app, the phone app,
a schedule, another agent — uses the Mac only while away mode is on
(:func:`remote_word`).

Captain for Windows has the same away mode, over the same socket: what the
person reads names the computer the question came from ("Your PC (…)",
"said at the PC"), from what its app said in its hello.

A PC also sends its questions while it is used through a remote connection
(Chrome Remote Desktop, Remote Desktop, …), away mode or not: Windows passes
the clicks such a connection brings on as a program's, so the person looking
at the PC can't answer its question there. Such a question says ``"remote":
true``; it is taken with away mode off, carries the same answers as one from
away, and away mode going off doesn't take it back (the PC decides all of
that again on its side).
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from captain_claw.flight_deck import person_asks
from captain_claw.logging import get_logger

log = get_logger(__name__)

# What a question may be answered with from away, by kind: (id, the words on the button).
ANSWERS: dict[str, tuple[tuple[str, str], ...]] = {
    "app": (("not_now", "Not now"), ("once", "Only now")),
    "yes": (("no", "Don't"), ("yes", "Allow this once")),
}
# A yes that lasts, for either kind: only when the computer offers it for this question (an app
# from before it doesn't; neither does one that asks about something allowed once at most).
LONGER: tuple[tuple[str, str], ...] = (("half_hour", "Allow for the next 30 min"), ("always", "Always allow"))
# "Skip it" in the dialog is a no.
DECLINED = {"app": "not_now", "yes": "no"}
KEEP_MIN_S, KEEP_MAX_S = 30.0, 600.0
MAX_OPEN_PER_MAC = 5
MAX_TITLE, MAX_DETAIL, MAX_COVERS = 200, 400, 320
TELEGRAM_WAIT_S = 8.0
CALLBACK = "mh"          # a Telegram button's data: "mh:<question id>:<which answer>"
_MAC_ID_RE = re.compile(r"^q_[0-9a-f]{8,32}$")
_CALLBACK_RE = re.compile(r"^mh:(xa_[0-9a-f]{16}):([0-3])$")
# What the browser tool asks of a browser that changes nothing there (browser_hands.py).
BROWSER_READS = frozenset({"status", "tabs", "screenshot", "zoom", "read_page", "find", "page_text", "read"})

# Where a turn came from (turn_source.py) when that is not a chat the person is having at
# a computer: the words an agent and the Mac's record read. Flight Deck's own pages, the
# browser extension and Captain for Mac are not here; neither is "" (no word about it).
_REMOTE: dict[str, str] = {
    "telegram": "Telegram", "whatsapp": "WhatsApp", "messenger": "Messenger", "discord": "Discord",
    "app": "the Captain app", "glasses": "smart glasses", "device": "a device",
    "scheduled": "a scheduled task", "flow": "a flow", "autonomy": "autonomous work",
    "taskboard": "a task handed over", "agent": "another agent", "api": "the API", "link": "an agent link",
    "exam": "an exam", "public": "a public page", "member": "a shared agent's member",
}
# Flight Deck's own pages and the person's own computer.
_HERE = frozenset({"", "web", "line", "browser"})

_NOTE = {
    "app": "From here you can allow it for this task only. “Always” and “Never” are said at the {}.",
    "yes": "From here you can allow this one step, once.",
}
# The same when a longer yes is offered: what it covers is in the computer's own words before it.
_NOTE_LONGER = {"app": "“Never” is said at the {}.", "yes": ""}


def offered(kind: str, answers: Any, covers: str) -> tuple[tuple[str, str], ...]:
    """The answers this question is put with: the two its kind always has, and a longer yes when the
    computer lists it among the question's *answers* and says what it *covers*. The words on the
    buttons are ours; an answer we don't know is left out."""
    said = {str(a.get("id") or "") for a in answers if isinstance(a, dict)} if isinstance(answers, list) else set()
    return ANSWERS[kind] + (tuple(a for a in LONGER if a[0] in said) if covers else ())


def _help(away: Any, word: str) -> str:
    """What is said under the question: the computer's words about it, what a longer yes covers, and what can be
    said from here."""
    longer = len(away.answers) > len(ANSWERS[away.kind])
    tail = " ".join(x for x in ((away.covers, _NOTE_LONGER[away.kind].format(word)) if longer
                                else (_NOTE[away.kind].format(word),)) if x)
    room = person_asks.MAX_HELP - len(tail) - 1
    return f"{away.detail[:room].rstrip()} {tail}".strip()


def _word(conn: Any) -> str:
    """The computer a question came from, in a sentence: "PC" for Captain for Windows, else "Mac"."""
    return "PC" if str(getattr(conn, "os", "") or "") == "windows" else "Mac"


def _why(away: Any) -> str:
    """Why the question reached the person here, after "Your PC (…)"."""
    if getattr(away, "remote", False):
        return "asks. You're using it through a remote connection, where a click on its question doesn't count."
    return "asks while you're away."


def remote_word(origin: str) -> str:
    """Where a turn from *origin* came from, when it isn't a chat the person is
    having at a computer ("" when it is, or nothing was said). A source this
    list doesn't know is not at the Mac."""
    source = str(origin or "").split(":", 1)[0].strip().lower()
    if source in _HERE:
        return ""
    return _REMOTE.get(source, "somewhere else")


@dataclass(eq=False)
class _Away:
    conn: Any                    # the Mac's connection (mac_hands._Conn)
    mac_id: str                  # the Mac's id for the question
    kind: str
    owner: str
    slug: str
    title: str
    ask_id: str                  # the question's id here (person_asks: xa_…)
    answers: tuple[tuple[str, str], ...] = ()   # what it can be answered with (offered)
    detail: str = ""             # the computer's words under the title
    covers: str = ""             # … and about what a longer yes covers
    ask: person_asks.Ask | None = None
    via: str = "Flight Deck"     # where the answer came from
    chat: str = ""               # the Telegram chat and message that carry its buttons
    message: int = 0
    task: asyncio.Task | None = None
    over: str = ""               # why it is over before an answer ("answered_here", "moved_on", "lost", …)
    remote: bool = False         # sent because the PC is used through a remote connection, not because of away mode
    created: float = field(default_factory=time.time)


_OPEN: dict[str, _Away] = {}     # by the question's id here
_ACTING: dict[tuple[str, str], int] = {}   # (owner, agent) → its browser steps that change something, in flight
_BG: set[asyncio.Task] = set()


def reset_for_tests() -> None:
    for a in list(_OPEN.values()):
        if a.task is not None:
            a.task.cancel()
    _OPEN.clear()
    _ACTING.clear()


def _line(value: Any, limit: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:limit].rstrip()


def open_count(conn: Any) -> int:
    return sum(1 for a in _OPEN.values() if a.conn is conn)


def _find(conn: Any, mac_id: str) -> _Away | None:
    return next((a for a in _OPEN.values() if a.conn is conn and a.mac_id == mac_id), None)


def _pages_can_tell_the_person() -> bool:
    from captain_claw.flight_deck.auth import _fd_auth_enabled

    return _fd_auth_enabled()


async def _not_out(conn: Any, mac_id: str, why: str) -> None:
    """Tell the Mac this question isn't out on the person's phone (any more)."""
    if getattr(conn, "closed", False):
        return
    with contextlib.suppress(Exception):
        await conn.send({"type": "ask_closed", "id": mac_id, "why": why})


async def asked(conn: Any, msg: dict) -> str:
    """The Mac's ``ask``: put it to its person. Checked and noted here; carried
    (Telegram, the dialog, the bell) in a task of its own, so the Mac's other
    messages are read meanwhile. Returns what happened, for logs and tests."""
    mac_id = str(msg.get("id") or "")
    kind = str(msg.get("kind") or "")
    if not _MAC_ID_RE.match(mac_id):
        return "bad"
    title = _line(msg.get("title"), MAX_TITLE)
    if kind not in ANSWERS or not title:
        await _not_out(conn, mac_id, "bad")
        return "bad"
    remote = msg.get("remote") is True
    if not getattr(conn, "away", False) and not remote:
        await _not_out(conn, mac_id, "away_off")
        return "away_off"
    if _find(conn, mac_id) is not None:
        return "known"
    if _ACTING.get((str(conn.user_id), _line(msg.get("agent"), 80))):
        # The asking agent is changing something in the person's browser right now: nothing it
        # does there may land on this question. It stays at the Mac.
        await _not_out(conn, mac_id, "moved_on")
        return "busy"
    if open_count(conn) >= MAX_OPEN_PER_MAC:
        await _not_out(conn, mac_id, "too_many")
        return "too_many"
    try:
        keep = float(msg.get("keep") or KEEP_MAX_S)
    except (TypeError, ValueError, OverflowError):
        keep = KEEP_MAX_S
    keep = max(KEEP_MIN_S, min(keep, KEEP_MAX_S)) if keep == keep else KEEP_MAX_S
    covers = _line(msg.get("covers"), MAX_COVERS)
    away = _Away(conn=conn, mac_id=mac_id, kind=kind, owner=str(conn.user_id), slug=_line(msg.get("agent"), 80),
                 title=title, ask_id="xa_" + secrets.token_hex(8), answers=offered(kind, msg.get("answers"), covers),
                 detail=_line(msg.get("detail"), MAX_DETAIL), covers=covers, remote=remote)
    _OPEN[away.ask_id] = away
    away.task = asyncio.create_task(_carry(away, keep))
    return "asked"


async def _carry(away: _Away, keep: float) -> None:
    """Put the question to the person, wait for the first answer, take it to the Mac."""
    answer = ""
    try:
        name = away.slug
        with contextlib.suppress(Exception):
            from captain_claw.flight_deck.agent_names import display_name

            name = await display_name(away.slug, away.owner) or away.slug
        word = _word(away.conn)
        mac = _line(getattr(away.conn, "mac", ""), 80) or word
        pages = _pages_can_tell_the_person()
        sent = False
        if _telegram_ready(away.owner):
            # First, so the bell knows whether a phone has it already. Not for long: a deck that
            # can't reach Telegram still shows the question in its pages.
            with contextlib.suppress(Exception):
                sent = await asyncio.wait_for(_telegram_send(away, mac), TELEGRAM_WAIT_S)
        if away.over:
            return
        if not pages and not sent:
            away.over = "no_channel"
            await _not_out(away.conn, away.mac_id, "no_channel")
            return
        questions = person_asks.check_questions({
            "id": "answer", "question": away.title, "choices": [words for _id, words in away.answers],
            "help": _help(away, word)})
        # The buttons are the phone's ring for it: the Line doesn't send a plain message as well
        # (to Telegram or to WhatsApp). Away mode is the person's own word that they want these
        # on their phone, so quiet hours don't hold them back.
        from captain_claw.flight_deck import line

        token = line.phones_done.set(True) if sent else None
        try:
            away.ask = await person_asks.open_ask(
                away.owner, source="agent", title=f"Your {word} ({mac})", agent_name=name, questions=questions,
                wait_s=keep, ask_id=away.ask_id, page=pages, quiet=not pages,
                ring=(away.title, f"Your {word} ({mac}) {_why(away)} Answer in Flight Deck, or at the {word}."),
                detail={"kind": "mac_" + away.kind, "mac": mac})
        except person_asks.AskError as exc:
            log.info("A Mac's question wasn't put: %s", exc)
            away.over = "refused"
            await _not_out(away.conn, away.mac_id, "refused")
            return
        finally:
            if token is not None:
                line.phones_done.reset(token)
        if away.over:                      # the Mac settled it while it was being put
            await person_asks.cancel(away.ask_id, away.owner)
        elif not getattr(away.conn, "closed", False):
            # The Mac tells its agent "the person was asked" only on this word.
            with contextlib.suppress(Exception):
                await away.conn.send({"type": "ask_out", "id": away.mac_id})
        done = None
        while done is None:
            done = await person_asks.wait_answer(away.ask, person_asks.MAX_WAIT_S)
        if done.get("ok"):
            said = (done.get("answers") or {}).get("answer")
            answer = next((aid for aid, words in away.answers if words == said), "")
        elif done.get("declined"):
            answer = DECLINED[away.kind]
        if away.over:
            answer = ""
        if answer and not getattr(away.conn, "closed", False):
            with contextlib.suppress(Exception):
                await away.conn.send({"type": "answer", "id": away.mac_id, "answer": answer, "via": away.via})
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        log.warning("Carrying a Mac's question failed", exc_info=True)
        away.over = away.over or "failed"
        await _not_out(away.conn, away.mac_id, "failed")
    finally:
        _OPEN.pop(away.ask_id, None)
        with contextlib.suppress(Exception):
            await _telegram_close(away, answer)


async def _end(away: _Away, why: str, *, wait: bool = True) -> None:
    """*wait* False: from the Mac's receive loop, which never waits for the deck's own bookkeeping."""
    if not away.over:
        away.over = why
    if away.ask is None:
        return
    if wait:
        await person_asks.cancel(away.ask_id, away.owner)
        return

    async def cancel() -> None:
        with contextlib.suppress(Exception):
            await person_asks.cancel(away.ask_id, away.owner)

    task = asyncio.create_task(cancel())
    _BG.add(task)
    task.add_done_callback(_BG.discard)


async def over(conn: Any, msg: dict) -> bool:
    """The Mac's ``ask_over``: the question is settled there, or no longer wanted."""
    away = _find(conn, str(msg.get("id") or ""))
    if away is None:
        return False
    await _end(away, _line(msg.get("why"), 40) or "over", wait=False)
    return True


async def dropped(conn: Any, *, away_only: bool = False) -> None:
    """The Mac's connection is gone, or away mode went off there (*away_only*): its
    questions close — then only those away mode sent, not a remote connection's."""
    for away in [a for a in _OPEN.values() if a.conn is conn and not (away_only and a.remote)]:
        await _end(away, "lost", wait=False)


async def agent_acted(owner: str, slug: str) -> int:
    """The agent goes on to change something in the person's browser: the
    questions its Mac requests asked are taken back first, here and on the
    Mac. So what it does there is never the answer. Returns how many."""
    mine = [a for a in _OPEN.values() if a.owner == owner and a.slug == slug and not a.over]
    remote = {id(a.conn) for a in mine if a.remote}
    for away in mine:
        await _end(away, "moved_on")
    # The Mac may hold an answer already given, for the same step sent again: that is over too.
    from captain_claw.flight_deck import mac_hands

    for conn in list(mac_hands._CONNS.get(str(owner), [])):
        if (getattr(conn, "away", False) or id(conn) in remote) and not getattr(conn, "closed", False):
            with contextlib.suppress(Exception):
                await conn.send({"type": "moved_on", "agent": slug})
    return len(mine)


@contextlib.asynccontextmanager
async def acting(owner: str, slug: str):
    """Around an agent's browser step that changes something: its Mac questions are taken back
    before it, and none of its is put to the person while it runs."""
    key = (str(owner), str(slug))
    _ACTING[key] = _ACTING.get(key, 0) + 1
    try:
        await agent_acted(owner, slug)
        yield
    finally:
        left = _ACTING.get(key, 1) - 1
        if left > 0:
            _ACTING[key] = left
        else:
            _ACTING.pop(key, None)


# ── Telegram: the question with buttons ───────────────────────────────

def _telegram_ready(user_id: str) -> bool:
    try:
        from captain_claw.flight_deck import telegram_shared

        return bool(telegram_shared._state.token and telegram_shared.owner_chat(user_id))
    except Exception:  # noqa: BLE001
        return False


async def _telegram_send(away: _Away, mac: str) -> bool:
    from captain_claw.flight_deck import telegram_shared

    chat = telegram_shared.owner_chat(away.owner)
    token = telegram_shared._state.token
    if not chat or not token:
        return False
    word = _word(away.conn)
    text = f"💻 {away.title}\n{_help(away, word)}\n\nYour {word} ({mac}) {_why(away)}"
    buttons = [{"text": words, "callback_data": f"{CALLBACK}:{away.ask_id}:{i}"} for i, (_id, words) in enumerate(away.answers)]
    keys = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]      # two in a row: more are cut off on a phone
    data = await telegram_shared.call(token, "sendMessage", {
        "chat_id": int(chat), "text": text[:3900], "disable_web_page_preview": True,
        "reply_markup": {"inline_keyboard": keys}})
    result = data.get("result") if isinstance(data, dict) and data.get("ok") else None
    if isinstance(result, dict) and isinstance(result.get("message_id"), int):
        away.chat, away.message = chat, result["message_id"]
        return True
    return False


async def _telegram_close(away: _Away, answer: str) -> None:
    """The buttons go, and the message says how it ended."""
    if not away.message:
        return
    from captain_claw.flight_deck import telegram_shared

    token = telegram_shared._state.token
    if not token:
        return
    if answer:
        words = next((w for aid, w in away.answers if aid == answer), "")
        tail = f"You answered: {words}." if away.via == "Telegram" else f"Answered in Flight Deck: {words}."
    elif away.over == "answered_here":
        tail = f"Answered at the {_word(away.conn)}."
    elif away.over and away.over != "expired":
        tail = "No longer asked."
    else:
        tail = "Not answered in time."
    with contextlib.suppress(Exception):
        await telegram_shared.call(token, "editMessageText", {
            "chat_id": int(away.chat), "message_id": away.message, "text": f"💻 {away.title}\n{tail}"[:3900],
            "reply_markup": {"inline_keyboard": []}})


async def telegram_pressed(cbq: dict, tg_user: str) -> str | None:
    """A button of one of these messages was pressed. None: not one of ours.
    Counted only from the Mac's own person, in their own chat with the deck's
    bot, on the message that carries the question, while it is open."""
    m = _CALLBACK_RE.match(str(cbq.get("data") or ""))
    if m is None:
        return None
    from captain_claw.flight_deck import telegram_shared

    token = telegram_shared._state.token
    away = _OPEN.get(m.group(1))
    message = cbq.get("message") if isinstance(cbq.get("message"), dict) else {}

    async def say(text: str) -> None:
        if token:
            with contextlib.suppress(Exception):
                await telegram_shared.call(token, "answerCallbackQuery",
                                           {"callback_query_id": str(cbq.get("id") or ""), "text": text})

    async def is_over() -> str:
        await say("That question is over.")
        # Buttons nothing stands behind any more (the deck was restarted meanwhile) don't stay up.
        chat = (message.get("chat") or {}).get("id") if isinstance(message.get("chat"), dict) else None
        if token and chat is not None and isinstance(message.get("message_id"), int) \
                and (away is None or message.get("message_id") != away.message):
            with contextlib.suppress(Exception):
                await telegram_shared.call(token, "editMessageReplyMarkup", {
                    "chat_id": chat, "message_id": message["message_id"], "reply_markup": {"inline_keyboard": []}})
        return "mac_away:over"

    theirs = away is not None and telegram_shared.owner_chat(away.owner)
    if away is None or away.over or away.ask is None or not theirs or theirs != str(tg_user):
        if away is not None and theirs != str(tg_user):
            await say("That question is over.")       # somebody else's press changes nothing, buttons included
            return "mac_away:over"
        return await is_over()
    if not away.message or message.get("message_id") != away.message:
        return await is_over()
    which = int(m.group(2))
    if which >= len(away.answers):           # not a button this message has
        return await is_over()
    _id, words = away.answers[which]
    before, away.via = away.via, "Telegram"
    try:
        person_asks.answer(away.ask_id, away.owner, answers={"answer": words}, page=False)
    except (KeyError, person_asks.AskError):
        away.via = before
        return await is_over()
    await say(f"{words}.")
    return "mac_away:answered"
