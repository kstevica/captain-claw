"""Watching a model's thinking as it streams.

A thinking model can get stuck before it acts: it has decided, and then says
"OK, making the call now" a few hundred times instead of making it, until
the server's own ceiling ends the call. One such call cost two minutes and
tens of thousands of tokens on a step that needed neither. Nothing is gained
by letting it run: the same words come back, so the thinking is stopped and
the call is asked once more with thinking off (see the provider's streamed
call).

Two signs, both read from the thinking text alone:

- ``LOOP``: the recent thinking is the same few sentences over and over (a
  short round of them, or a long round seen over a longer stretch), or one
  passage come back whole many times.
- ``LIMIT``: the thinking is past the ceiling that goes with the effort the
  call was asked for. An effort level is a depth somebody picked; a server
  that takes no notice of it still gets held to it here. A call nobody picked
  a level for has only a far ceiling, against a server with none of its own.

Thinking that is long but moving, on a level that allows it, is left alone.
"""

from __future__ import annotations

import re

LOOP = "loop"
LIMIT = "limit"

# Thinking is read again each time this much more of it has arrived, and not
# before there is enough of it for "the same few sentences" to mean anything.
CHECK_EVERY = 1_500
MIN_CHARS = 6_000

# The stretch that is read: long enough to hold a loop's every turn many times.
TAIL = 6_000
# In it: at least this many sentences, of which at most this share differ.
# Measured on some 860 long passages of real thinking: the loops sat at 0.11
# and under, everything else at 0.28 and over.
MIN_UNITS = 40
MAX_FRESH = 0.2
# A loop whose round is fifty sentences long looks half fresh in that stretch.
# Over four times as much it does not (0.13 against 0.77 for the least fresh
# ordinary thinking).
LONG_TAIL = 24_000
LONG_MIN_UNITS = 160
LONG_MAX_FRESH = 0.3
# A sentence shorter than this (a bracket, a fence, "OK.") says nothing.
MIN_UNIT = 6

# One passage of this length, come back whole this many times in the stretch:
# a loop with no sentences in it. A draft written out three or four times while
# the model revises it is not one.
PASSAGE = 240
PASSAGE_TIMES = 6

# Ceilings in characters of thinking for one call, by the effort asked for
# (about 3.5 characters a token). Generous: several times what a model that
# follows the level writes. ``None`` under a level: no ceiling but the far one.
CEILINGS: dict[str, int | None] = {
    "minimal": 8_000,
    "low": 16_000,
    "medium": 48_000,
    "on": 48_000,
    "high": 120_000,
    "xhigh": None,
    "max": None,
}
# No level picked (the model's own default): only a server with no ceiling of
# its own ever gets here.
FAR_CEILING = 240_000

_SPLIT = re.compile(r"[\n\r]+|(?<=[.!?…])\s+")
_EDGES = re.compile(r"^[\W_]+|[\W_]+$")
_SPACE = re.compile(r"\s+")


def ceiling_for(effort: str | None) -> int | None:
    """The most thinking, in characters, one call at *effort* may stream."""
    if effort in CEILINGS:
        limit = CEILINGS[effort]
        return FAR_CEILING if limit is None else limit
    return FAR_CEILING


def _units(text: str) -> list[str]:
    out = []
    for piece in _SPLIT.split(text):
        unit = _SPACE.sub(" ", _EDGES.sub("", piece)).lower()
        if len(unit) >= MIN_UNIT:
            out.append(unit)
    return out


def _stale(text: str, least: int, fresh: float) -> bool:
    units = _units(text)
    return len(units) >= least and len(set(units)) <= len(units) * fresh


def goes_in_circles(text: str) -> bool:
    """Whether the end of *text* is thinking that only repeats itself."""
    if len(text) < MIN_CHARS:
        return False
    tail = text[-TAIL:]
    if _stale(tail, MIN_UNITS, MAX_FRESH):
        return True
    if len(text) >= LONG_TAIL and _stale(text[-LONG_TAIL:], LONG_MIN_UNITS, LONG_MAX_FRESH):
        return True
    passage = tail[-PASSAGE:]
    return bool(passage.strip()) and tail.count(passage) >= PASSAGE_TIMES


class ThinkingWatch:
    """Fed each piece of thinking as it arrives; says when to stop it.

    ``feed`` answers ``LOOP``, ``LIMIT`` or ``None``. Once what the model
    writes for the reader (its answer, a tool call) has begun, ``disarm`` it:
    stopping then would throw away what was already shown.
    """

    def __init__(self, effort: str | None = None, *, limit: int | None = None, at_most: int | None = None) -> None:
        self.limit = limit if limit is not None else ceiling_for(effort)
        if at_most:                      # the call's own ceiling, never above its level's
            self.limit = min(self.limit, at_most)
        self.chars = 0
        self.armed = True
        self._tail = ""
        self._since_check = 0

    def disarm(self) -> None:
        self.armed = False

    def feed(self, piece: str) -> str | None:
        if not self.armed or not piece:
            return None
        self.chars += len(piece)
        self._tail = (self._tail + piece)[-LONG_TAIL:]
        if self.limit and self.chars > self.limit:
            return LIMIT
        self._since_check += len(piece)
        if self.chars < MIN_CHARS or self._since_check < CHECK_EVERY:
            return None
        self._since_check = 0
        return LOOP if goes_in_circles(self._tail) else None
