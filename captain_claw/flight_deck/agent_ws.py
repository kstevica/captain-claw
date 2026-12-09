"""Flight Deck's own websocket connections to its agents.

Flight Deck connects to an agent's ``/ws`` to deliver something — a delegated
result, a run's completion, a hand-over, a lane note, a task — never to read
the chat history. The agent sends that history as ONE ``replay_batch`` frame
when anything connects; on a long session it is many MB, and a client on the
websockets default limit (1 MiB) died on it ("1009 message too big") and lost
the message it came to deliver.

* :func:`no_replay` asks the agent to skip the history (``?replay=0``); it
  still sends ``replay_done``, which these clients wait for.
* :data:`MAX_FRAME` is the frame limit they connect with: an agent still on
  older code sends the history anyway.
* :func:`deliver` sends one frame and waits briefly for the agent to take it,
  retrying (:data:`RETRY_DELAYS`) only while nothing went out — a frame that
  was sent is never sent twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

log = logging.getLogger("flight_deck")

MAX_FRAME = 64 * 1024 * 1024
# Seconds before each retry of a delivery that failed before its frame went
# out (the agent restarting, waking, busy accepting).
RETRY_DELAYS: tuple[float, ...] = (5.0, 20.0)


def no_replay(url: str) -> str:
    """*url* (``ws://host:port/ws[?token=…]``) asking the agent to skip the
    session replay."""
    return f"{url}{'&' if '?' in url else '?'}replay=0"


async def deliver(url: str, payload: dict[str, Any], *, what: str, open_timeout: float = 10,
                  ack_timeout: float = 30) -> bool:
    """Connect to the agent at *url* (without the replay), wait for its welcome
    and ``replay_done``, send *payload* and wait up to *ack_timeout* for its
    first answer. True once the frame went out. *what* names it in the log."""
    import websockets

    url = no_replay(url)
    delays = (0.0, *RETRY_DELAYS)
    last = ""
    for attempt, delay in enumerate(delays):
        if delay:
            await asyncio.sleep(delay)
        sent = False
        try:
            async with websockets.connect(url, open_timeout=open_timeout, close_timeout=5,
                                          max_size=MAX_FRAME) as ws:
                welcome = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                if welcome.get("type") != "welcome":
                    log.warning("%s: unexpected handshake from the agent", what)
                    return False
                while True:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                    if msg.get("type") == "replay_done":
                        break
                await ws.send(json.dumps(payload))
                sent = True
                try:
                    await asyncio.wait_for(ws.recv(), timeout=ack_timeout)
                except asyncio.TimeoutError:
                    pass
            return True
        except Exception as exc:  # noqa: BLE001 — retried below, or logged
            if sent:
                return True  # it went out; the socket closed while we waited
            last = str(exc)
            if attempt + 1 < len(delays):
                log.info("%s: delivery failed, retrying: %s", what, last)
    log.warning("%s: delivery failed after %d tries: %s", what, len(delays), last)
    return False
