"""What the person's devices that lend their hands to agents have in common.

Captain for Chrome lends a browser (``browser_hands.py``) and Captain for Mac
lends a Mac (``mac_hands.py``). Each keeps a socket open to Flight Deck; an
agent's request goes down it as an ``act`` and the device's answer comes back
as a ``result``. This module holds the parts both use, so they behave the same:

* the first message on a socket (:func:`read_hello`);
* the table of open sockets per person (:func:`register`, :func:`unregister`,
  :func:`live`) — one socket per paired device, a bounded number per person;
* an act's way there and back (:func:`round_trip`), and what an agent gets of
  the device's answer (:func:`clean_result`: bounded, known keys only);
* the acts that ended, kept for the person's Activity (:func:`keep_recent`).

Each module keeps its own tables and words; the tables are passed in. Nothing
here decides who may use a device: that is each module's own caller check.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect


def now() -> float:
    return time.monotonic()


async def close(ws: WebSocket, code: int, reason: str) -> None:
    try:
        await ws.close(code=code, reason=reason)
    except Exception:
        pass


async def read_hello(ws: WebSocket, wait_s: float) -> dict | None:
    """Accept the socket and read its first message, which must say who is
    there (``{"type": "hello", …}``). None: it didn't, and the socket is closed."""
    await ws.accept()
    try:
        first = json.loads(await asyncio.wait_for(ws.receive_text(), wait_s))
    except (asyncio.TimeoutError, ValueError, WebSocketDisconnect, RuntimeError, KeyError):
        await close(ws, 4400, "Say hello first.")
        return None
    if not isinstance(first, dict) or first.get("type") != "hello":
        await close(ws, 4400, "Say hello first.")
        return None
    return first


async def deny(ws: WebSocket, error: str) -> None:
    """A device whose token isn't one that may connect here: told so, then closed."""
    try:
        await ws.send_text(json.dumps({"type": "denied", "error": error}))
    except Exception:
        pass
    await close(ws, 4401, "Not connected.")


def stopped_list(raw: Any) -> tuple[str, ...]:
    """The agents the person stopped on the device, as it says them."""
    if not isinstance(raw, list):
        return ()
    return tuple(str(s)[:80] for s in raw[:200] if isinstance(s, str) and s)


# ── The table of open sockets ─────────────────────────────────────────
#
# ``conns``: person → their devices' sockets. A socket has ``user_id``,
# ``token_id``, ``last_seen`` and ``closed``. ``acts``: act id → an act, which
# has ``conn`` and ``future``.


def fail_acts(acts: dict, conn: Any, why: str) -> None:
    for act in list(acts.values()):
        if act.conn is conn and not act.future.done():
            act.future.set_result({"ok": False, "error": why})


def register(conns: dict, acts: dict, conn: Any, *, limit: int, what: str = "browser") -> None:
    """Add *conn*. The same device reconnecting replaces its old socket; past
    *limit* per person, the one heard from longest ago goes."""
    mine = [c for c in conns.get(conn.user_id, []) if not c.closed]
    for old in [c for c in mine if c.token_id == conn.token_id]:
        old.closed = True
        fail_acts(acts, old, f"The {what} reconnected; ask again.")
    mine = [c for c in mine if not c.closed]
    while len(mine) >= limit:
        oldest = min(mine, key=lambda c: c.last_seen)
        oldest.closed = True
        fail_acts(acts, oldest, f"The {what} was replaced by another.")
        mine.remove(oldest)
    mine.append(conn)
    conns[conn.user_id] = mine


def unregister(conns: dict, acts: dict, conn: Any, *, what: str = "browser") -> None:
    conn.closed = True
    left = [c for c in conns.get(conn.user_id, []) if c is not conn and not c.closed]
    if left:
        conns[conn.user_id] = left
    else:
        conns.pop(conn.user_id, None)
    fail_acts(acts, conn, f"The {what} disconnected before it answered.")


def live(conns: dict, user_id: str, stale_s: float) -> list:
    """The person's sockets that are open and were heard from lately."""
    at = now()
    return [c for c in conns.get(str(user_id), []) if not c.closed and at - c.last_seen < stale_s]


# ── An act's answer ───────────────────────────────────────────────────


def clip_text(value: Any, limit: int) -> str:
    s = value if isinstance(value, str) else ("" if value is None else str(value))
    return s if len(s) <= limit else s[: limit - 40] + f"\n… (cut at {limit:,} characters)"


def clean_result(msg: dict, *, content_limit: int, data_limit: int, image_limit: int,
                 failed: str = "The browser couldn't do that.") -> dict:
    """What the agent gets from the device's answer — bounded, known keys only."""
    out: dict[str, Any] = {"ok": bool(msg.get("ok"))}
    if msg.get("content") is not None:
        out["content"] = clip_text(msg.get("content"), content_limit)
    if msg.get("error"):
        out["error"] = clip_text(msg.get("error"), 4000)
    image = msg.get("image")
    if isinstance(image, str) and image and len(image) <= image_limit:
        out["image"] = image
        out["image_type"] = "image/png" if msg.get("image_type") == "image/png" else "image/jpeg"
    data = msg.get("data")
    if isinstance(data, dict):
        try:
            text = json.dumps(data, ensure_ascii=False)
        except (TypeError, ValueError):
            text = ""
        if text and len(text) <= data_limit:
            out["data"] = data
    if not out["ok"] and not out.get("error"):
        out["error"] = failed
    return out


async def round_trip(conn: Any, act: Any, message: dict, wait_s: float, *, timed_out: str) -> dict | None:
    """Send *message* (an ``act``) down *conn* and wait for its answer on
    ``act.future``. None: it couldn't be sent at all. No answer in *wait_s*:
    the device is told to drop it (``cancel``) and the agent gets *timed_out*. The same
    word goes to the device when whoever waited here was itself stopped."""
    try:
        await conn.send(message)
    except Exception:
        return None
    try:
        return await asyncio.wait_for(asyncio.shield(act.future), wait_s)
    except asyncio.TimeoutError:
        try:
            await conn.send({"type": "cancel", "id": act.id})
        except Exception:
            pass
        return {"ok": False, "timeout": True, "error": timed_out}
    except asyncio.CancelledError:
        try:
            await conn.send({"type": "cancel", "id": act.id})
        except Exception:
            pass
        raise


# ── The acts that ended, for the person's Activity ────────────────────


def keep_recent(recent: dict, user_id: str, row: dict, keep: int) -> None:
    """Remember *row* for *user_id*, the newest *keep* only (in memory: a
    restart forgets them)."""
    kept = recent.get(user_id)
    if kept is None:
        kept = recent[user_id] = deque(maxlen=keep)
    kept.append(row)
