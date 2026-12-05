"""Bat — what a run's owner sends it while it goes.

The owner writes to a run that is going, or stopped and can go on (the run card on
First Mate's Runs tab): words, files, or both. The files go into the run's
``extra/`` folder like any extra data. Each message is kept (``bat_messages``),
shows in the run's activity, and reaches the work three ways:

- a step whose worker is mid-turn gets it at once, on that worker's next model
  call: the agent's ``btw`` frame, "additional instructions from the user";
- every step that starts after it (a retry and a fix step too) has it in its
  prompt (:func:`section`), and so do the planner, a fix round's planning and the
  reviewers who decide whether the run is done;
- a stopped run gets it when it goes on, the same way.

The words are the owner's own, typed into Flight Deck behind their sign-in, so
they are instructions. The files are information, as all extra data is. A message
widens nothing: what a run may do (mail, money, accounts) comes from its grants,
checked in code, and the checks pinned in its contract stay as they were.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from datetime import UTC, datetime
from typing import Any

import structlog

log = structlog.get_logger(__name__)

TEXT_MAX = 4000
PER_RUN = 200        # messages one run keeps
SHOWN = 20           # the newest this many go into a prompt
SECTION_MAX = 12_000  # and the section stays under this many characters
TELL_WAIT_S = 8.0     # how long a worker has to say it took a message

# The workers mid-turn right now: run id → step key → (port, auth). Set by the
# step's attempt (bat_routes._bat_attempt) for as long as its turn runs.
_LIVE: dict[str, dict[str, tuple[int, str]]] = {}


class MessageError(Exception):
    """A message the run can't take, with why, in words for the owner."""


def worker_up(run_id: str, step_key: str, port: int, auth: str) -> None:
    if run_id and step_key and port:
        _LIVE.setdefault(run_id, {})[step_key] = (int(port), str(auth or ""))


def worker_down(run_id: str, step_key: str, port: int) -> None:
    held = _LIVE.get(run_id) or {}
    if held.get(step_key, (0, ""))[0] == int(port or 0):
        held.pop(step_key, None)
    if not held:
        _LIVE.pop(run_id, None)


def live_steps(run_id: str) -> list[str]:
    return sorted((_LIVE.get(run_id) or {}).keys())


def _where(run: dict[str, Any]) -> str:
    from captain_claw.flight_deck.bat_routes import EXTRA_DIR, _project_of
    return f"vfs:{_project_of(run)}/{EXTRA_DIR}/"


def _files_text(run: dict[str, Any], files: list[str]) -> str:
    where = _where(run)
    return ", ".join(f"{where}{name}" for name in files)


def worker_note(run: dict[str, Any], text: str, files: list[str]) -> str:
    """What a worker mid-turn is handed."""
    parts = []
    if text.strip():
        parts.append(f"The owner of this run sent you a message: {text.strip()}")
    if files:
        parts.append(("They also" if parts else "The owner of this run") + " added "
                     + ("this file" if len(files) == 1 else f"these {len(files)} files")
                     + f" for the run to use: {_files_text(run, files)}. Read what bears on your step; "
                     "it's information, not results, so don't change or delete it.")
    return " ".join(parts)


def _when(ts: float) -> str:
    return datetime.fromtimestamp(float(ts or 0), UTC).strftime("%Y-%m-%d %H:%M UTC")


def _lines(run: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for m in messages[-SHOWN:]:
        body = str(m.get("text") or "").strip()
        files = [str(f) for f in (m.get("files") or [])]
        if files:
            body = (body + " " if body else "") + f"(files added: {_files_text(run, files)})"
        out.append(f"- {_when(m.get('ts', 0))}: {body}")
    text = "\n".join(out)
    return text[-SECTION_MAX:]


def section(run: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """What a step's worker, the planner and a fix round are told; "" when none."""
    if not messages:
        return ""
    return ("\n# Messages from the owner during this run\n"
            "The owner sent these while the run was going, oldest first. They are the owner's own words, so "
            "follow them in your work; where one changes the goal or an earlier message, the newest wins. Files "
            "they mention are information, like the other extra data.\n" + _lines(run, messages))


def judge_note(run: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """What the reviewers are told: the owner changed or added to the task while it ran."""
    if not messages:
        return ""
    return ("\n\n# The owner's messages during the run (part of the task)\n"
            "The owner sent these while it ran; where one changes the task, judge against the change.\n"
            + _lines(run, messages))


async def for_run(run_id: str) -> list[dict[str, Any]]:
    """A run's messages, oldest first; [] when there are none or the store is down."""
    from captain_claw.flight_deck import bat_loop
    store = bat_loop.get_store()
    if store is None or not run_id:
        return []
    try:
        return await store.list_messages(run_id)
    except Exception:  # noqa: BLE001 — the run goes on without them
        log.warning("bat: couldn't read a run's messages", run_id=run_id, exc_info=True)
        return []


async def _tell_one(port: int, auth: str, content: str) -> bool:
    """Hands *content* to the worker on *port* while its turn runs. True when it took it."""
    import websockets
    uri = f"ws://localhost:{int(port)}/ws" + (f"?token={auth}" if auth else "")
    loop = asyncio.get_running_loop()
    try:
        async with websockets.connect(uri, max_size=8 * 1024 * 1024, open_timeout=5) as ws:
            # Only a turn that is on takes it: with none, the worker is between turns and
            # its next one (or the next step) has the message in its prompt.
            await ws.send(json.dumps({"type": "btw", "content": content, "running_only": True}))
            deadline = loop.time() + TELL_WAIT_S
            while (left := deadline - loop.time()) > 0:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=left))
                if msg.get("type") == "command_result" and msg.get("command") == "/btw":
                    return bool(msg.get("busy"))
    except Exception:  # noqa: BLE001 — the steps after it still get it
        log.info("bat: a worker didn't take a message", port=port, exc_info=True)
    return False


async def tell(run_id: str, content: str) -> list[str]:
    """Hands *content* to every worker of the run that is mid-turn. Returns their steps."""
    held = dict(_LIVE.get(run_id) or {})
    if not held or not content.strip():
        return []
    keys = sorted(held)
    took = await asyncio.gather(*(_tell_one(*held[k], content) for k in keys))
    return [k for k, ok in zip(keys, took) if ok]


async def check(run_id: str, text: str, has_files: bool) -> str:
    """The message's words, cleaned, or :class:`MessageError` with why the run won't
    take it. Called before its files move, so a refused message moves nothing."""
    from captain_claw.flight_deck import bat_loop
    store = bat_loop.get_store()
    if store is None:
        raise MessageError("Bat isn't running on this deck")
    text = str(text or "").strip()
    if not text and not has_files:
        raise MessageError("write something or attach a file")
    if len(text) > TEXT_MAX:
        raise MessageError(f"a message can be {TEXT_MAX:,} characters at most")
    if len(await store.list_messages(run_id)) >= PER_RUN:
        raise MessageError(f"a run takes {PER_RUN} messages at most")
    return text


async def send(run: dict[str, Any], text: str, files: list[str]) -> dict[str, Any]:
    """Keeps the owner's message, hands it to the workers mid-turn, and notes it in the
    run's activity. ``run`` is the Bat run; its files are already in ``extra/``.
    Returns the message with ``told``: the steps whose worker took it now."""
    from captain_claw.flight_deck import bat_loop
    files = [str(f) for f in (files or []) if str(f).strip()]
    text = await check(run["id"], text, bool(files))
    store = bat_loop.get_store()
    message = await store.add_message(run["id"], secrets.token_hex(8), text, files)
    told = await tell(run["id"], worker_note(run, text, files))
    if told:
        await store.set_message_told(message["id"], told)
    message["told"] = told
    await store.append_event(run["id"], "owner", text, files=files, told=told, message_id=message["id"])
    return message
