"""The deck's model relay (``captain_claw/model_relay``): started, watched, and
handed to the process agents Flight Deck spawns.

The switch is the admin setting ``llm_relay_enabled`` (off by default);
``FD_LLM_RELAY=1`` or ``=0`` overrides it for the deck. On, Flight Deck runs one
relay process and gives each process agent it spawns the relay's address and
token, so the agent's model calls go there and the agent never loads LiteLLM.
Off, agents call LiteLLM themselves, as before.

* **Which agents.** Process agents on a normal deck. Not Docker agents (the relay
  listens on 127.0.0.1 only) and not a serving deck's users' processes (their
  sandbox needs the relay's port first): both call LiteLLM themselves.
* **Its environment.** The basics a process needs (``serving_deck.basic_env``) and
  its token: no provider key. An agent sends its own key with each call.
* **Restarts.** The relay keeps running when Flight Deck stops, as the agents do.
  A Flight Deck that starts finds it by its state file and ``/health``, and keeps
  it when it runs this code; one from older code is replaced on the same port
  with the same token, so agents already running find the new one.
* **Switching off** takes effect for agents as they start. The relay keeps
  running while an agent that was started with it is alive.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from captain_claw.flight_deck import proc_compat
from captain_claw.logging import get_logger
from captain_claw.model_relay import TOKEN_ENV, URL_ENV, code_version

log = get_logger(__name__)

DIR_NAME = "llm_relay"
SETTING = "llm_relay_enabled"
ENV_SWITCH = "FD_LLM_RELAY"
# The registry entry's mark: this agent was started with the relay's address.
ENTRY_FLAG = "llm_relay"

_START_TIMEOUT = 60.0  # LiteLLM's import on a small ARM board takes a while
_STOP_TIMEOUT = 15.0
_WATCH_EVERY = 10.0
_HOST = "127.0.0.1"


def env_switch() -> bool | None:
    """``FD_LLM_RELAY``: on, off, or not set (the admin setting decides)."""
    raw = (os.environ.get(ENV_SWITCH) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def can_run_here() -> tuple[bool, str]:
    """Whether this deck can run a relay at all, and why not."""
    if getattr(sys, "_MEIPASS", None):
        return False, "a frozen build has no Python to run the relay with"
    from captain_claw.flight_deck import serving_deck

    if serving_deck.active():
        return False, "a serving deck's sandboxed processes can't reach it yet"
    try:
        import importlib.util

        if importlib.util.find_spec("litellm") is None:
            return False, "LiteLLM isn't installed"
    except (ImportError, ValueError):
        return False, "LiteLLM isn't installed"
    return True, ""


async def setting_on() -> bool:
    """The admin setting (``FD_LLM_RELAY`` overrides it)."""
    switch = env_switch()
    if switch is not None:
        return switch
    try:
        from captain_claw.flight_deck.admin_routes import _load_system_config
        from captain_claw.flight_deck.auth import get_db

        cfg = _load_system_config(await get_db().get_system_setting("fd:system-config"))
    except Exception:  # noqa: BLE001 — no settings yet: the default
        return False
    return bool(cfg.get(SETTING))


def _free_port(preferred: int = 0) -> int:
    """*preferred* when nothing listens there, else a free one."""
    for port in ((preferred, 0) if preferred else (0,)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((_HOST, port))
            except OSError:
                continue
            return int(sock.getsockname()[1])
    raise OSError("no free port for the model relay")


def _package_root() -> str:
    """The folder that holds the ``captain_claw`` package, for the relay's
    ``PYTHONPATH``: a checkout run without installing still finds it."""
    import captain_claw

    return str(Path(captain_claw.__file__).resolve().parent.parent)


class Relay:
    def __init__(self, data_dir: Path, in_use: Callable[[], bool] | None = None) -> None:
        self.root = Path(data_dir) / DIR_NAME
        self._in_use = in_use or (lambda: False)
        self._proc: subprocess.Popen | None = None
        self._port = 0
        self._pid = 0
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._failures = 0
        self._retry_at = 0.0
        self._code = code_version()
        self.last_error = ""

    # ── files ───────────────────────────────────────────────────────

    def token(self) -> str:
        path = self.root / "relay.secret"
        try:
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        value = secrets.token_urlsafe(32)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(value)
        return value

    def _info(self) -> dict[str, Any]:
        try:
            raw = json.loads((self.root / "relay.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write_info(self, pid: int, port: int) -> None:
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        tmp = self.root / "relay.json.tmp"
        tmp.write_text(json.dumps({"pid": pid, "port": port, "code": self._code}), encoding="utf-8")
        os.replace(tmp, self.root / "relay.json")

    # ── state ───────────────────────────────────────────────────────

    def url(self) -> str:
        return f"http://{_HOST}:{self._port}" if self._port else ""

    def agent_env(self) -> dict[str, str]:
        """What an agent spawned now gets: the relay's address and token, or
        nothing while it isn't running."""
        if not self._port:
            return {}
        return {URL_ENV: self.url(), TOKEN_ENV: self.token()}

    def status(self) -> dict[str, Any]:
        return {"running": bool(self._port), "pid": self._pid or None, "port": self._port or None,
                "error": self.last_error or None}

    async def _health(self, port: int) -> dict[str, Any] | None:
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                r = await client.get(f"http://{_HOST}:{port}/health",
                                     headers={"Authorization": f"Bearer {self.token()}"})
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    async def _adopt(self) -> bool:
        """The relay a previous Flight Deck started, if it still runs this code."""
        info = self._info()
        pid, port = int(info.get("pid") or 0), int(info.get("port") or 0)
        if not (pid and port and proc_compat.pid_alive(pid)):
            return False
        health = await self._health(port)
        if not health or int(health.get("pid") or 0) != pid:
            return False
        if health.get("code") != self._code:
            log.info("Model relay runs older code; replacing it", pid=pid, port=port)
            await self._end(pid)
            return False
        self._port, self._pid = port, pid
        return True

    def _env(self) -> dict[str, str]:
        from captain_claw.flight_deck import serving_deck

        env = serving_deck.basic_env(os.environ)
        for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMPDIR", "TEMP", "TMP"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        root = _package_root()
        env["PYTHONPATH"] = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p)
        env["PYTHONUNBUFFERED"] = "1"
        env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        env[TOKEN_ENV] = self.token()
        return env

    async def _spawn(self) -> None:
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        port = _free_port(int(self._info().get("port") or 0))
        out = open(self.root / "relay.log", "ab")  # noqa: SIM115 — handed to the child
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "captain_claw.model_relay", "--port", str(port)],
                cwd=str(self.root), env=self._env(),
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                # Its own session: it outlives Flight Deck, as the agents do.
                start_new_session=True, creationflags=proc_compat.NO_WINDOW,
            )
        finally:
            out.close()
        self._write_info(self._proc.pid, port)
        deadline = time.monotonic() + _START_TIMEOUT
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            code = self._proc.poll()
            if code is not None:
                self._proc = None
                raise RuntimeError(f"the model relay exited (code {code}); see {self.root / 'relay.log'}")
            health = await self._health(port)
            if health and int(health.get("pid") or 0) == self._proc.pid:
                self._port, self._pid = port, self._proc.pid
                log.info("Model relay started", pid=self._pid, port=port)
                return
        pid, self._proc = self._proc.pid, None
        await self._end(pid)
        raise RuntimeError("the model relay didn't come up in time")

    async def _end(self, pid: int) -> None:
        if not pid or not proc_compat.pid_alive(pid):
            return
        proc_compat.terminate(pid)
        deadline = time.monotonic() + _STOP_TIMEOUT
        while proc_compat.pid_alive(pid) and time.monotonic() < deadline:
            if proc_compat.reaped(pid):  # our own child, ended: no zombie left "alive"
                break
            await asyncio.sleep(0.2)
        if proc_compat.pid_alive(pid):
            proc_compat.kill(pid)
        if self._proc is not None and self._proc.pid == pid:
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            self._proc = None

    # ── control ─────────────────────────────────────────────────────

    async def ensure(self) -> None:
        """Run the relay when the deck wants it or an agent still uses it;
        stop it when neither."""
        async with self._lock:
            ok, why = can_run_here()
            on = await setting_on()
            wanted = ok and (on or self._in_use())
            if not wanted:
                self.last_error = why if (on and not ok) else ""
                if self._port or self._info().get("pid"):
                    await self._stop_locked()
                return
            if self._port and await self._health(self._port):
                self._failures = 0
                return
            if self._port:
                log.warning("Model relay stopped answering; starting it again", pid=self._pid)
                await self._end(self._pid)
                self._port, self._pid = 0, 0
            if time.monotonic() < self._retry_at:
                return
            try:
                if not await self._adopt():
                    await self._spawn()
                self._failures = 0
                self.last_error = ""
            except Exception as exc:  # noqa: BLE001 — agents call LiteLLM themselves meanwhile
                self._failures += 1
                self._retry_at = time.monotonic() + min(300.0, 5.0 * 2 ** min(self._failures, 6))
                self.last_error = str(exc)
                log.warning("Model relay not started", error=str(exc), failures=self._failures)

    async def _stop_locked(self) -> None:
        pid = self._pid
        if not pid:
            # One a previous Flight Deck left: only a pid the relay itself confirms.
            info = self._info()
            port = int(info.get("port") or 0)
            health = await self._health(port) if port else None
            if health and int(health.get("pid") or 0) == int(info.get("pid") or 0):
                pid = int(health["pid"])
        self._port, self._pid = 0, 0
        if pid:
            log.info("Model relay stopped", pid=pid)
            await self._end(pid)
        try:
            (self.root / "relay.json").unlink()
        except OSError:
            pass

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(_WATCH_EVERY)
            try:
                await self.ensure()
            except Exception:  # noqa: BLE001 — the next round tries again
                log.warning("Model relay watch failed", exc_info=True)

    def start_watching(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._watch())

    async def detach(self) -> None:
        """Flight Deck is stopping: stop watching, leave the relay running."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


_RELAY: Relay | None = None


def get() -> Relay | None:
    return _RELAY


async def start(data_dir: Path, in_use: Callable[[], bool] | None = None) -> Relay:
    """From Flight Deck's start, before its agents are started again: the relay
    is up (or found) first, so they get its address."""
    global _RELAY
    relay = _RELAY = Relay(data_dir, in_use)
    try:
        await relay.ensure()
    finally:
        relay.start_watching()
    return relay


async def refresh() -> None:
    """The admin changed the setting: act on it now, not at the next watch."""
    if _RELAY is not None:
        await _RELAY.ensure()


def agent_env() -> dict[str, str]:
    return _RELAY.agent_env() if _RELAY is not None else {}


async def shutdown() -> None:
    if _RELAY is not None:
        await _RELAY.detach()
