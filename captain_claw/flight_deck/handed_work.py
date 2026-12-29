"""Work one of the deck's agents gave another, while it is going on.

An agent hands work to another (the ``flight_deck`` tool's ``task`` / ``ask`` /
``delegate`` / ``consult``): the deck carries it, and the other agent does it on
its automation lane. The person saw "Working…" beside that agent and nothing
else: not whose work it was, what it was, or how far along; its chat opened on
lane A, where nothing happens. The deck sees every step go by on the connection
it holds for the answer, so it keeps the count here, for the agent list
(``ProcessInfo.handed``) and the strip over both agents' chats.

In memory only: a piece of work lives as long as the connection that carries
it, which a restart of the deck ends too.

:class:`Patience` is how long the deck waits for that answer: by silence, not by
the clock. A build that took longer than the old fixed limit went on working
while its asker was told it never answered, and the answer went nowhere.
"""

from __future__ import annotations

import itertools
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

WHAT_MAX = 200     # the task's opening words, as the strip shows them
DOING_MAX = 120
# However busy it looks, nobody waits longer than this for one answer.
LONGEST_S = 6 * 3600.0

_ids = itertools.count(1)
_going: dict[int, Work] = {}


@dataclass
class Work:
    kind: str                  # task | ask | delegate | consult
    from_slug: str
    from_name: str
    to_slug: str
    what: str = ""
    id: int = field(default_factory=lambda: next(_ids))
    asked_at: float = field(default_factory=time.time)
    started_at: float = 0.0    # when the agent took it (0: it waits for its turn)
    steps: int = 0
    doing: str = ""            # its last step, as the agent words it ("Running: npm test")
    said: str = ""             # what it last said between steps, in its own words
    # Sent along with the message: the agent names it when the turn it begins
    # is this one. Until then the connection is on its main chat and what it
    # says is about that (the agent's automation lane may be taken).
    frame_id: str = field(default_factory=lambda: f"hw-{uuid.uuid4().hex[:16]}")

    def note(self, frame_type: str, data: dict[str, Any] | None, *, now: float | None = None) -> None:
        """One frame of the agent's turn, as the deck's connection got it."""
        data = data or {}
        if not self.started_at:
            if frame_type == "status" and data.get("client_msg_id") == self.frame_id:
                self.started_at = time.time() if now is None else now
            return
        if frame_type == "monitor" and data.get("tool_name"):
            self.steps += 1
        elif frame_type == "thinking" and data.get("tool"):
            self.doing = _one_line(str(data.get("text") or ""), DOING_MAX) or self.doing
        elif frame_type == "narration":
            self.said = about(str(data.get("text") or "")) or self.said

    def view(self, *, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        return {
            "id": self.id, "kind": self.kind, "from_slug": self.from_slug, "from_name": self.from_name,
            "what": self.what, "waiting": not self.started_at, "steps": self.steps, "doing": self.doing,
            "said": self.said,
            "seconds": max(0, int(now - (self.started_at or self.asked_at))),
        }


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def about(message: str) -> str:
    """A text's opening words (a task, or what the agent says between steps):
    its first line with something said in it, without the marks around it."""
    for line in str(message or "").splitlines():
        words = re.sub(r"[*_`#>]+", "", line).strip(" -:\t")
        if words:
            return _one_line(words, WHAT_MAX)
    return ""


@contextmanager
def going(kind: str, *, from_slug: str, from_name: str, to_slug: str, message: str) -> Iterator[Work]:
    """The work while it is carried: listed on entry, gone on exit however it ends."""
    work = Work(kind=kind, from_slug=from_slug, from_name=from_name, to_slug=to_slug, what=about(message))
    _going[work.id] = work
    try:
        yield work
    finally:
        done(work)


def done(work: Work) -> None:
    """It is answered (or given up): off the list. More than once is fine."""
    _going.pop(work.id, None)


def for_agent(slug: str, *, now: float | None = None) -> list[dict[str, Any]]:
    """What *slug* has been given and not yet answered, oldest first."""
    return [w.view(now=now) for w in sorted(_going.values(), key=lambda w: w.id) if slug and w.to_slug == slug]


class Patience:
    """How long to wait for an answer: until the agent has said nothing for
    *quiet_s* (every frame of its turn starts that over), and never past
    *longest_s* in all. ``Patience(t, longest_s=t)`` is a plain time limit."""

    def __init__(self, quiet_s: float, *, longest_s: float = LONGEST_S, now: float) -> None:
        self.quiet_s = float(quiet_s)
        self._end = now + max(float(longest_s), self.quiet_s)
        self._quiet_end = now + self.quiet_s

    def heard(self, now: float) -> None:
        self._quiet_end = now + self.quiet_s

    def left(self, now: float) -> float:
        return min(self._end, self._quiet_end) - now


def reset() -> None:
    """Forget everything (tests)."""
    _going.clear()
