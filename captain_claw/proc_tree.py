"""End a command together with everything it started.

``kill()`` on the shell ends the shell alone. Of ``build && test`` the program
that was running lives on, keeps its processor and its files, and holds the
output pipes, so whoever waits for the command to be over waits for it too.

So a command starts in a session of its own (:func:`own_session`), and
:func:`kill_tree` ends what is in that session and what descends from the
command: a program may have moved to a group of its own (``timeout`` does) or
to a session of its own (a supervisor's workers).
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from typing import Any

from captain_claw import proc_stats
from captain_claw.logging import get_logger

log = get_logger(__name__)

IS_WINDOWS = os.name == "nt"
_PS_TIMEOUT_S = 3.0
_TASKKILL_TIMEOUT_S = 5.0


def _has_terminal() -> bool:
    """Whether this process has a terminal a person can type at."""
    try:
        os.close(os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY))
    except OSError:
        return False
    return True


def own_session() -> dict[str, Any]:
    """How to start a command so that all of it can be ended later: keyword
    arguments for ``asyncio.create_subprocess_shell`` (or ``Popen``).

    Not for an agent run by hand in a terminal: a command in another session
    can't ask there for a password (``sudo``, ``ssh``). Its descendants are
    ended one by one. Windows has no sessions; ``taskkill`` walks the tree."""
    if IS_WINDOWS or _has_terminal():
        return {}
    return {"start_new_session": True}


def _parents() -> dict[int, int]:
    """pid → parent pid of every process on this machine."""
    if sys.platform.startswith("linux"):
        return {pid: row[1] for pid, row in proc_stats._read_proc().items()}
    out = subprocess.run(  # noqa: S603
        ["ps", "-axo", "pid=,ppid="],  # noqa: S607
        capture_output=True, text=True, timeout=_PS_TIMEOUT_S, check=False, stdin=subprocess.DEVNULL,
    ).stdout
    rows = (line.split() for line in out.splitlines())
    return {int(row[0]): int(row[1]) for row in rows if len(row) == 2}


def _descendants(pid: int, parents: dict[int, int]) -> list[int]:
    """What *pid* started, and what that started, parents before children."""
    children: dict[int, list[int]] = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)
    found: list[int] = []
    todo = [pid]
    while todo:
        for child in children.get(todo.pop(0), []):
            if child != pid and child not in found:
                found.append(child)
                todo.append(child)
    return found


def _in_session(sid: int, pids: Any) -> list[int]:
    found = []
    for pid in pids:
        with contextlib.suppress(OSError):
            if os.getsid(pid) == sid:
                found.append(pid)
    return found


def _kill(pids: list[int]) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):  # it ended meanwhile
            os.kill(pid, signal.SIGKILL)


def kill_tree(pid: int | None) -> None:
    """End the command started as *pid* and all it started, now. Never raises.

    Blocking, for some milliseconds: it also runs while its caller is being
    cancelled, when nothing may be awaited. *pid* is a child of this process;
    it may have ended already, and what it left in its session is found."""
    if not pid or pid <= 1 or pid == os.getpid():
        return
    if IS_WINDOWS:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(  # noqa: S603
                ["taskkill", "/PID", str(pid), "/T", "/F"],  # noqa: S607
                capture_output=True, timeout=_TASKKILL_TIMEOUT_S, check=False,
                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)  # no taskkill: at least the command itself
        return
    parents: dict[int, int] | None = None
    try:
        # Read before anything is killed: an orphan no longer says whose it was.
        parents = _parents()
    except Exception as exc:  # noqa: BLE001 — its session is still ended below
        log.warning("Processes of a command not listed", pid=pid, error=str(exc))
    # Once it has ended and been collected its number may be someone else's.
    if parents is None or parents.get(pid) == os.getpid():
        # The shell first, so that it doesn't start the next part of `a; b`.
        _kill([pid, *_descendants(pid, parents or {})])
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        # What it started while the list was read, or left behind when it
        # ended. (A command sharing this process's session has no such.)
        _kill(_in_session(pid, _parents()))
