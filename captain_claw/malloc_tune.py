"""Give memory the process has freed back to the system (Linux, glibc).

A long-running deck makes a few dozen outgoing requests a minute, some with
bodies of a megabyte or more, and on Python 3.14 their dead objects can wait
an hour or more for the cycle collector. Freed in bulk, that memory stays with
glibc's allocator instead of going back to the system: per-thread arenas keep
their free space, and glibc raises its "use mmap" threshold each time a large
block is freed, so later large blocks come from the arenas too. RSS then
follows the busiest moment so far and creeps up for days. On one such deck
one ``malloc_trim(0)`` took RSS from 869 MB to 664 MB in 0.03 s, with no Python
object freed; a full collection beforehand had given back 1 MB.

``install()`` does three things, and only on Linux with glibc:

* at most ``ARENA_MAX`` malloc arenas, so idle threads don't each keep a heap;
* a fixed mmap threshold (``MMAP_THRESHOLD``): blocks that big are mapped on
  their own and go back to the system the moment they're freed;
* a daemon thread that calls ``malloc_trim(0)`` every ``TRIM_EVERY`` seconds.

``MALLOC_ARENA_MAX`` / ``MALLOC_MMAP_THRESHOLD_`` in the environment win over
the first two; ``CAPTAIN_MALLOC_TUNE=off`` turns the whole thing off.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

# mallopt() parameters, from glibc's <malloc.h>.
M_MMAP_THRESHOLD = -3
M_ARENA_MAX = -8

ARENA_MAX = 2
MMAP_THRESHOLD = 128 * 1024
TRIM_EVERY = 600.0

_lock = threading.Lock()
_installed = False
_stop = threading.Event()
_thread: threading.Thread | None = None


def disabled() -> bool:
    return os.environ.get("CAPTAIN_MALLOC_TUNE", "").strip().lower() in ("off", "0", "false", "no")


def _glibc() -> Any | None:
    """glibc through ctypes, or None (another OS, or musl: no malloc_trim)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.gnu_get_libc_version  # noqa: B018 - glibc only
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return libc


def trim() -> bool:
    """Return free heap memory to the system now. False when there's no glibc."""
    libc = _glibc()
    if libc is None:
        return False
    libc.malloc_trim(0)
    return True


def _trim_loop(libc: Any, every: float) -> None:
    while not _stop.wait(every):
        try:
            libc.malloc_trim(0)
        except Exception:  # never take the process down over housekeeping
            pass


def install(*, trim_every: float = TRIM_EVERY) -> bool:
    """Tune glibc's allocator once and start the trim thread. True when in place."""
    global _installed, _thread
    with _lock:
        if _installed:
            return True
        if disabled():
            return False
        libc = _glibc()
        if libc is None:
            return False
        settings = []
        if not os.environ.get("MALLOC_ARENA_MAX"):
            libc.mallopt(M_ARENA_MAX, ARENA_MAX)
            settings.append(f"arenas<={ARENA_MAX}")
        if not os.environ.get("MALLOC_MMAP_THRESHOLD_"):
            libc.mallopt(M_MMAP_THRESHOLD, MMAP_THRESHOLD)
            settings.append(f"mmap>={MMAP_THRESHOLD // 1024} KiB")
        if trim_every > 0:
            _stop.clear()
            _thread = threading.Thread(target=_trim_loop, args=(libc, trim_every),
                                       name="malloc-trim", daemon=True)
            _thread.start()
            settings.append(f"trim every {trim_every:.0f} s")
        _installed = True
    log.info("Allocator tuned: %s", ", ".join(settings) or "nothing to change")
    return True


def stop() -> None:
    """Stop the trim thread (tests). The allocator settings stay."""
    global _installed, _thread
    with _lock:
        _stop.set()
        thread, _thread = _thread, None
        _installed = False
    if thread is not None:
        thread.join(timeout=2)
