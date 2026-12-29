"""What a running command is doing to the machine: is it working, or waiting?

A command that prints nothing looks the same from outside whether it is
computing on every core or hanging on a dead connection. The processor time of
its process tree tells the two apart. Read from ``/proc`` on Linux and from
``ps`` on macOS; anywhere else (or when a read fails) there is no answer, and
whoever asked leaves that part out.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass

_PS_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class TreeUse:
    """A process and everything it started, taken together."""

    count: int            # processes in the tree
    cores: float          # processor cores in use right now (0.02 = next to nothing)
    of_cores: int         # cores the machine has
    memory_mb: float
    busiest: str          # name of the process using the most processor ("" when none does)


def _tree(pid: int, parents: dict[int, int]) -> set[int]:
    """*pid* and all its descendants, from a pid → parent map."""
    if pid not in parents:
        return set()
    children: dict[int, list[int]] = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)
    found: set[int] = set()
    todo = [pid]
    while todo:
        p = todo.pop()
        if p in found:
            continue
        found.add(p)
        todo += children.get(p, [])
    return found


# ── Linux ────────────────────────────────────────────────────────────


def _parse_stat(raw: str) -> tuple[str, int, int, int] | None:
    """``(name, parent, processor ticks, resident pages)`` of one
    ``/proc/<pid>/stat`` line. The name sits in brackets and may hold spaces
    or brackets itself, so the fields are counted from the last one."""
    start, end = raw.find("("), raw.rfind(")")
    if start < 0 or end < start:
        return None
    rest = raw[end + 1:].split()
    try:
        return raw[start + 1:end], int(rest[1]), int(rest[11]) + int(rest[12]), int(rest[21])
    except (IndexError, ValueError):
        return None


def _read_proc(root: str = "/proc") -> dict[int, tuple[str, int, int, int]]:
    table: dict[int, tuple[str, int, int, int]] = {}
    try:
        names = os.listdir(root)
    except OSError:
        return table
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"{root}/{name}/stat", encoding="utf-8", errors="replace") as fh:
                row = _parse_stat(fh.read())
        except OSError:
            continue  # it ended meanwhile
        if row is not None:
            table[int(name)] = row
    return table


async def _measure_linux(pid: int, window: float) -> TreeUse | None:
    before = await asyncio.to_thread(_read_proc)
    started = time.monotonic()
    if pid not in before:
        return None
    await asyncio.sleep(window)
    after = await asyncio.to_thread(_read_proc)
    seconds = max(0.001, time.monotonic() - started)
    tree = _tree(pid, {p: row[1] for p, row in after.items()})
    if not tree:
        return None
    ticks = os.sysconf("SC_CLK_TCK") or 100
    page = os.sysconf("SC_PAGE_SIZE") or 4096
    # A process born within the window counts from zero.
    used = {p: max(0, after[p][2] - (before[p][2] if p in before else 0)) for p in tree}
    top = max(used, key=lambda p: used[p])
    return TreeUse(
        count=len(tree),
        cores=sum(used.values()) / ticks / seconds,
        of_cores=os.cpu_count() or 1,
        memory_mb=sum(after[p][3] for p in tree) * page / 1_048_576,
        busiest=after[top][0] if used[top] else "",
    )


# ── macOS ────────────────────────────────────────────────────────────


def _parse_ps(text: str) -> dict[int, tuple[int, float, int, str]]:
    """pid → ``(parent, % of a core, resident KB, name)`` from ``ps`` rows."""
    table: dict[int, tuple[int, float, int, str]] = {}
    for line in text.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            table[int(parts[0])] = (
                int(parts[1]), float(parts[2].replace(",", ".")), int(parts[3]),
                os.path.basename(parts[4].strip()),
            )
        except ValueError:
            continue
    return table


async def _measure_ps(pid: int) -> TreeUse | None:
    process = await asyncio.create_subprocess_exec(
        "ps", "-axo", "pid=,ppid=,pcpu=,rss=,comm=",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), _PS_TIMEOUT_S)
    except (TimeoutError, asyncio.CancelledError):
        process.kill()
        await process.wait()
        raise
    table = _parse_ps(out.decode("utf-8", errors="replace"))
    tree = _tree(pid, {p: row[0] for p, row in table.items()})
    if not tree:
        return None
    top = max(tree, key=lambda p: table[p][1])
    return TreeUse(
        count=len(tree),
        cores=sum(table[p][1] for p in tree) / 100.0,
        of_cores=os.cpu_count() or 1,
        memory_mb=sum(table[p][2] for p in tree) / 1024,
        busiest=table[top][3] if table[top][1] > 0 else "",
    )


async def measure(pid: int | None, window: float = 1.0) -> TreeUse | None:
    """What *pid*'s process tree uses right now; None when it is gone or this
    machine can't say. Takes about *window* seconds on Linux."""
    if not pid:
        return None
    try:
        if sys.platform.startswith("linux"):
            return await _measure_linux(pid, window)
        if sys.platform == "darwin":
            return await _measure_ps(pid)
    except Exception:  # noqa: BLE001 — a missing figure, never a failed report
        return None
    return None
