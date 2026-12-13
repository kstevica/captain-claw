"""Which of the deck's process agents are in a turn right now, for the agent list.

The list showed "Working…" only for chats open in that browser, so an agent
its parent (or a scheduled task, or a channel) set to work looked idle. Each
agent says it itself (``GET /api/activity``, which the idle controller asks
too): this asks the running ones together, briefly, and keeps each answer a
few seconds, so several open lists ask an agent once.
"""

from __future__ import annotations

import asyncio
import time

import httpx

CACHE_S = 4.0      # an answer is used again this long
TIMEOUT_S = 1.5    # an agent slower than this keeps its last answer
_FORGET_S = 600.0  # an agent not asked about this long is forgotten

# slug → (when it was asked, whether it was in a turn)
_answers: dict[str, tuple[float, bool]] = {}


async def _ask(client: httpx.AsyncClient, entry: dict) -> bool | None:
    """The agent's own answer, or None (no port, no answer, or an agent from
    before /api/activity)."""
    port = int(entry.get("web_port") or 0)
    if not port:
        return None
    params = {"token": str(entry.get("web_auth") or "")} if entry.get("web_auth") else {}
    try:
        resp = await client.get(f"http://127.0.0.1:{port}/api/activity", params=params)
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None
    return bool(data.get("busy")) if isinstance(data, dict) else None


async def busy_slugs(entries: dict[str, dict], *, now: float | None = None) -> set[str]:
    """The slugs of *entries* (running agents' registry entries) whose agent
    says it is in a turn. An agent that doesn't answer in time keeps what it
    said last (one too busy to answer is still at work)."""
    if not entries:
        return set()
    now = time.time() if now is None else now
    due = {slug: entry for slug, entry in entries.items()
           if now - _answers.get(slug, (0.0, False))[0] >= CACHE_S}
    if due:
        async with httpx.AsyncClient(timeout=TIMEOUT_S, trust_env=False) as client:
            got = await asyncio.gather(*(_ask(client, entry) for entry in due.values()))
        for slug, busy in zip(due, got):
            last = _answers.get(slug, (0.0, False))[1]
            _answers[slug] = (now, last if busy is None else busy)
    for slug in [s for s, (at, _) in _answers.items() if now - at > _FORGET_S]:
        _answers.pop(slug, None)
    return {slug for slug in entries if _answers.get(slug, (0.0, False))[1]}


def reset() -> None:
    """Forget every answer (tests)."""
    _answers.clear()
