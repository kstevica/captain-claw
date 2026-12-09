"""The deck's side of the forked start (docs/serving-closed-agents-plan.md §6.10, P9).

On Linux a serving deck keeps one parent process (``captain_claw/serving_fork.py``)
that imported Captain once, and starts and wakes each served user's process by
asking it to fork one: about a quarter of a plain process's memory per active
user, and a start in under a second (§4).

* **The parent** gets a folder of its own under the deck's data
  (``serving-fork/``): an empty home and template, and its log. Its
  environment is the basics alone (``serving_deck.basic_env``): no key of any
  kind, no user's data. It runs with one OpenBLAS thread and LiteLLM's price
  list from its package, as forking needs.
* **A user's process** gets the same environment, sandbox flags, working
  folder and log as a plain one (``server._start_serving_process``). The deck
  tracks it by pid, as it does any process it didn't spawn itself.
* **No parent, no fork:** on macOS and Windows, with ``FD_SERVING_FORK=off``,
  while the parent is still importing, or when it is down, the deck starts a
  plain process, as before P9. A parent that failed is started again on a
  later start, at most once a minute.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

ENV = "FD_SERVING_FORK"            # "off": every user's process is a plain one
FOLDER = "serving-fork"            # under the deck's data folder
READY_TIMEOUT_S = 300.0            # the parent's imports
REPLY_TIMEOUT_S = 15.0             # one fork
RETRY_AFTER_S = 60.0               # a parent that failed is tried again after this

# Set when it starts, for forking to go well (serving_fork.py, §4).
PARENT_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}


class _Parent:
    """One parent process and what it said."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.buf = b""
        self.report: dict[str, Any] | None = None   # its "ready", once it came

    def alive(self) -> bool:
        return self.proc.poll() is None

    def readline(self, timeout: float) -> dict | None:
        """Its next line as JSON, or None (timed out, closed, not JSON)."""
        fd = self.proc.stdout.fileno()  # type: ignore[union-attr]
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            readable, _, _ = select.select([fd], [], [], left)
            if not readable:
                return None
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            msg = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        return msg if isinstance(msg, dict) else None


_lock = threading.Lock()           # one conversation with the parent at a time
_parent: _Parent | None = None
_failed_at = 0.0


def wanted(env: Mapping[str, str] | None = None) -> bool:
    """Whether this deck forks users' processes: on Linux, unless ``FD_SERVING_FORK=off``."""
    raw = ((env if env is not None else os.environ).get(ENV) or "").strip().lower()
    return sys.platform.startswith("linux") and hasattr(os, "fork") and raw not in ("off", "0", "false", "no")


def folder(data_dir: Path) -> Path:
    return Path(data_dir) / FOLDER


def parent_env(basics: Mapping[str, str], data_dir: Path) -> dict[str, str]:
    """The parent's environment: *basics* (no keys), its own empty home,
    temp folder and template under :func:`folder`, and :data:`PARENT_ENV`."""
    root = folder(data_dir)
    env = dict(basics)
    env.update({
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "tmp"),
        "CLAW_TEMPLATE_DIR": str(root / "template"),
        **PARENT_ENV,
    })
    # Its users' processes call the deck's model relay: the parent doesn't load
    # LiteLLM for them (serving_fork.entry_modules).
    from captain_claw.flight_deck import llm_relay
    from captain_claw.serving_fork import RELAY_ENV

    if llm_relay.agent_env():
        env[RELAY_ENV] = "1"
    return env


def status() -> dict[str, Any]:
    """What the parent is doing, for the deck's logs and tests."""
    parent = _parent
    return {"running": bool(parent and parent.alive()), "ready": bool(parent and parent.report is not None),
            "pid": parent.proc.pid if parent else None, "report": dict((parent and parent.report) or {})}


def _drop(parent: _Parent | None, why: str) -> None:
    """Forget *parent* and end it: until another starts, users' processes are
    plain ones. Called with the lock held."""
    global _parent, _failed_at
    _failed_at = time.monotonic()
    if parent is not None:
        if _parent is parent:
            _parent = None
        if parent.alive():
            try:
                parent.proc.kill()
            except OSError:
                pass
    log.warning("Served users' processes start as plain processes: the forking parent is down", reason=why)


def _wait_ready(parent: _Parent) -> None:
    # The only reader of this parent until its report is set.
    msg = parent.readline(READY_TIMEOUT_S)
    with _lock:
        if msg is None or not isinstance(msg.get("ready"), dict):
            _drop(parent, str((msg or {}).get("error") or "no answer"))
            return
        parent.report = msg["ready"]
    report = parent.report
    log.info("The forking parent is ready", seconds=report.get("seconds"), modules=report.get("modules"),
             native_threads=report.get("native_threads"), failed=report.get("failed") or None)
    if int(report.get("native_threads") or 0) > 1 or int(report.get("threads") or 0) > 1:
        log.warning("The forking parent has more than one thread: forked processes may hang", report=report)


def warm(data_dir: Path, basics: Mapping[str, str], *, python: str | None = None) -> bool:
    """Start the parent when this deck forks and none is running (nor failed
    in the last minute). It imports in the background; until it is ready,
    users get plain processes. Whether one is running now."""
    global _parent
    if not wanted():
        return False
    with _lock:
        if _parent is not None and _parent.alive():
            return True
        if _failed_at and time.monotonic() - _failed_at < RETRY_AFTER_S:
            return False
        root = folder(data_dir)
        for sub in ("home", "tmp", "template"):
            (root / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
        log_path = root / "parent.log"
        if log_path.exists():
            log_path.replace(root / "parent.log.1")
        try:
            with open(log_path, "a", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    [python or sys.executable, "-m", "captain_claw.serving_fork"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_fh,
                    cwd=str(root / "home"), env=parent_env(basics, data_dir), start_new_session=True)
        except OSError as exc:
            _drop(None, f"couldn't start it: {exc}")
            return False
        _parent = _Parent(proc)
        parent = _parent
    threading.Thread(target=_wait_ready, args=(parent,), name="serving-fork-ready", daemon=True).start()
    return True


def ready() -> bool:
    parent = _parent
    return bool(parent and parent.report is not None and parent.alive())


def start_user(*, env: Mapping[str, str], home: Path, log_file: Path, port: int,
               sandbox: list[str] | None) -> int | None:
    """Fork a served user's process: *env* exactly, working in *home*, its
    output to *log_file*, confined by the launcher's *sandbox* flags (None
    only when the deck runs without the sandbox), the web server on *port*.
    Its pid; None when no parent is ready (start a plain process)."""
    with _lock:
        parent = _parent
        if parent is None or parent.report is None:
            return None
        if not parent.alive():
            _drop(parent, f"it exited ({parent.proc.returncode})")
            return None
        cmd = {"start": {"env": dict(env), "home": str(home), "log": str(log_file), "port": int(port),
                         "sandbox": list(sandbox) if sandbox is not None else None}}
        try:
            parent.proc.stdin.write((json.dumps(cmd) + "\n").encode("utf-8"))  # type: ignore[union-attr]
            parent.proc.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError) as exc:
            _drop(parent, f"couldn't write to it: {exc}")
            return None
        reply = parent.readline(REPLY_TIMEOUT_S)
        if reply is None:
            _drop(parent, "no answer to a start")
            return None
    pid = reply.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        log.warning("The forking parent refused a start", error=str(reply.get("error") or "")[:300])
        return None
    return pid


def stop() -> None:
    """End the parent (the deck is going down). Users' processes it forked
    are their own: the deck stops them by pid, as it does any other."""
    global _parent
    with _lock:
        parent, _parent = _parent, None
    if parent is None or not parent.alive():
        return
    try:
        parent.proc.stdin.close()  # type: ignore[union-attr]
        parent.proc.wait(timeout=5)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        try:
            parent.proc.kill()
        except OSError:
            pass
