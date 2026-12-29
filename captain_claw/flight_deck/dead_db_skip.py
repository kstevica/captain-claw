"""Stop re-reading an agent database that keeps failing to open.

The deck's background passes — the spend ledger (:mod:`usage_spend`) and the
agent-cron scan (:mod:`agent_cron_routes`) — walk *every* agent folder on the
deck, running agents and long-stopped ones alike. A stopped agent whose
SQLite file was left in a broken state (a hot rollback journal from a process
that died mid-write, say) can never be opened read-only: SQLite would have to
recover it, which needs a write, so every pass throws ``OperationalError``
("attempt to write a readonly database") and logs it. On the Raspberry Pi a
single dead ``dubina-light-planner`` test agent did this on every pass for
weeks — hundreds of error lines a day, and a wasted open each time, for a file
that will never read again until it is touched.

This keeps a per-file failure count. After :data:`_THRESHOLD` consecutive
failures the file is quarantined and the scans skip it, until its modification
time changes — i.e. until the agent runs again and writes to it, which clears
the quarantine so a revived agent is picked straight back up. One line is
logged when a file is first quarantined and one when it recovers; the passes
go quiet in between.
"""

from __future__ import annotations

import threading
from pathlib import Path

from captain_claw.logging import get_logger

log = get_logger(__name__)

# Consecutive failed opens before a file is left alone.
_THRESHOLD = 3

_lock = threading.Lock()
# path -> (consecutive failures, mtime when last seen failing)
_state: dict[str, tuple[int, float]] = {}


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def should_skip(path: Path) -> bool:
    """True when *path* has failed to open :data:`_THRESHOLD` times in a row and
    has not been written since. A changed mtime re-arms it (the agent wrote
    again), so a recovered agent is read on the next pass."""
    key = str(path)
    with _lock:
        entry = _state.get(key)
        if entry is None or entry[0] < _THRESHOLD:
            return False
        count, when = entry
    if _mtime(path) != when:
        record_ok(path)  # written since it last failed: give it another try
        return False
    return True


def record_fail(path: Path) -> None:
    """Note a failed read of *path*; log once when it crosses into quarantine."""
    key = str(path)
    now = _mtime(path)
    with _lock:
        count = _state.get(key, (0, now))[0] + 1
        _state[key] = (count, now)
        crossed = count == _THRESHOLD
    if crossed:
        log.info("Deck scan: database left alone until it changes",
                 path=key, failures=count)


def record_ok(path: Path) -> None:
    """Clear any failure state for *path*; log once if it was quarantined."""
    key = str(path)
    with _lock:
        was = _state.pop(key, None)
    if was is not None and was[0] >= _THRESHOLD:
        log.info("Deck scan: database readable again", path=key)
