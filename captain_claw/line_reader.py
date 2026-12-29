"""Reading a program's output line by line, whatever the length of a line.

asyncio's ``readline()`` (and ``async for line in stream``) raises ValueError on
a line longer than the stream's limit, 64 KB unless one is given. A reader that
ends there leaves the pipe unread: the program blocks on its next prints, and
``process.wait()`` never returns. These two go on.

* :func:`read_line` — the whole line, for a reader that needs all of it.
* :func:`read_line_within` — of a line that is too long the start and the end,
  for a reader that must not hold whatever a program prints.
"""

from __future__ import annotations

import asyncio
from typing import NamedTuple


class Line(NamedTuple):
    """One line, with its newline if it had one; empty once the stream has ended."""

    start: bytes            # the whole line, unless a part was let go
    let_go: int = 0         # how many bytes are missing between start and end
    end: bytes = b""

    def text(self) -> str:
        """The line without its newline, saying what is missing from it."""
        start = self.start.decode("utf-8", errors="replace")
        if not self.let_go:
            return start.rstrip("\n")
        end = self.end.decode("utf-8", errors="replace").rstrip("\n")
        return f"{start} ... [{self.let_go:,} bytes of this line left out here] ... {end}"


async def read_line(stream: asyncio.StreamReader) -> bytes:
    """``stream.readline()``, but a line of any length comes back whole."""
    return (await _read(stream, None)).start


async def read_line_within(stream: asyncio.StreamReader, limit: int) -> Line:
    """The next line. Of one longer than ``limit`` bytes (its newline not
    counted) the first and the last half of that are kept; it is read to its
    end all the same, so the next call starts at the next line."""
    return await _read(stream, max(1, limit // 2))


async def _read(stream: asyncio.StreamReader, half: int | None) -> Line:
    start, end, size = bytearray(), bytearray(), 0
    ended = newline = False
    while not ended:
        try:
            piece, ended = await stream.readuntil(b"\n"), True
        except asyncio.IncompleteReadError as exc:      # the stream has ended
            piece, ended = exc.partial, True
        except asyncio.LimitOverrunError as exc:        # more of this line is to come
            piece = await stream.readexactly(exc.consumed)
        newline = piece[-1:] == b"\n"
        if newline:
            piece = piece[:-1]
        size += len(piece)
        if half is None:
            start += piece
        else:
            room = half - len(start)
            start += piece[:room]
            end += piece[room:]
            del end[:-half]
    let_go = size - len(start) - len(end)
    tail = b"\n" if newline else b""
    if let_go:
        return Line(bytes(start), let_go, bytes(end) + tail)
    return Line(bytes(start + end) + tail)
