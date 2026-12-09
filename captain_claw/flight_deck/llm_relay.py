"""The deck's model relay (``captain_claw/model_relay``): started, watched, and
handed to the process agents Flight Deck spawns.

The switch is the admin setting ``llm_relay_enabled`` (off by default);
``FD_LLM_RELAY=1`` or ``=0`` overrides it for the deck. On, Flight Deck runs one
relay process and gives each process agent it spawns the relay's address and
token, so the agent's model calls go there and the agent never loads LiteLLM.
Off, agents call LiteLLM themselves, as before.

* **Which agents.** Process agents, and a serving deck's users' processes (their
  sandbox may connect to the relay's port). Not Docker agents: the relay listens
  on 127.0.0.1 only, so they call LiteLLM themselves.
* **Who may call it** (``model_relay/access.py``). Flight Deck sends the relay a
  snapshot of its agents: each one's web token (as a hash), and for a served
  user's process the endpoints of its template's models, the only ones its
  calls may go to. It is sent with a control token agents never get, again
  whenever the agents change, and to a relay that started without it.
* **Its environment.** The basics a process needs (``serving_deck.basic_env``) and
  its token: no provider key. An agent sends its own key with each call.
* **Flight Deck's own calls** (R4) go there too while the switch is on: Flight
  Deck lists itself in the snapshot under a caller token made for this run and
  hands it to its own stand-in (``relay_client.use``), never to its children.
* **Restarts.** The relay keeps running when Flight Deck stops, as the agents do.
  A Flight Deck that starts finds it by its state file and ``/health``, and keeps
  it when it runs this code; one from older code is replaced on the same port
  with the same token, so agents already running find the new one.
* **Switching off** takes effect for agents as they start. The relay keeps
  running while an agent that was started with it is alive.
"""

from __future__ import annotations

import asyncio
import hashlib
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
# What the relay calls Flight Deck's own calls.
DECK_SLUG = "flight-deck"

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
        # A frozen build (the desktop app) has no Python to run the relay with.
        return False, "the desktop app can't run it yet"
    try:
        import importlib.util

        if importlib.util.find_spec("litellm") is None:
            return False, "LiteLLM isn't installed on this machine"
    except (ImportError, ValueError):
        return False, "LiteLLM isn't installed on this machine"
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
    """*preferred* when nothing listens there, else a free one.

    A relay started again keeps its port: the agents already running have its
    address. The one that ended closed its agents' connections itself, which
    leaves them waiting out TIME_WAIT on that port; the relay's server binds
    it anyway (SO_REUSEADDR), so this probe does too. Not on Windows, where
    SO_REUSEADDR would let it bind a port in use."""
    for port in ((preferred, 0) if preferred else (0,)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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


def snapshot_version(snapshot: dict[str, Any]) -> str:
    """The snapshot's content, as a short hash: the relay reports the one it
    holds, so Flight Deck sends only a changed one."""
    body = {k: v for k, v in snapshot.items() if k != "version"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]


class Relay:
    def __init__(self, data_dir: Path, in_use: Callable[[], bool] | None = None,
                 snapshot: Callable[[], dict[str, Any]] | None = None) -> None:
        self.root = Path(data_dir) / DIR_NAME
        self._in_use = in_use or (lambda: False)
        self._snapshot = snapshot or (lambda: {"secret_sha256": "", "agents": {}})
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._proc: subprocess.Popen | None = None
        self._port = 0
        self._pid = 0
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._failures = 0
        self._retry_at = 0.0
        self._code = code_version()
        self.last_error = ""
        # Flight Deck's own caller token, for this run only (relay_client.use).
        self._caller = secrets.token_urlsafe(32)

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

    def control_path(self) -> Path:
        """The file holding the control token, made on first use. Flight Deck
        and the relay read it; no agent gets it."""
        path = self.root / "relay.control"
        try:
            if path.read_text(encoding="utf-8").strip():
                return path
        except OSError:
            pass
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(secrets.token_urlsafe(32))
        return path

    def _control_token(self) -> str:
        return self.control_path().read_text(encoding="utf-8").strip()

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
        """The relay's health, asked with the control token — or the agents'
        token, which is all a relay from before the control token knows (so
        Flight Deck can still find it and replace it)."""
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                for token in (self._control_token(), self.token()):
                    r = await client.get(f"http://{_HOST}:{port}/health",
                                         headers={"Authorization": f"Bearer {token}"})
                    if r.status_code == 200:
                        return r.json()
                    if r.status_code != 401:
                        return None
        except (httpx.HTTPError, ValueError):
            return None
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
        was = int(self._info().get("port") or 0)
        port = _free_port(was)
        if was and port != was:
            log.warning("Model relay moves to another port; agents already running keep calling "
                        "the old one until they start again", was=was, now=port)
        out = open(self.root / "relay.log", "ab")  # noqa: SIM115 — handed to the child
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "captain_claw.model_relay", "--port", str(port),
                 "--control-file", str(self.control_path())],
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

    # ── who may call ────────────────────────────────────────────────

    async def push_snapshot(self, *, known: str | None = None) -> bool:
        """Send the relay the current snapshot of who may call it, unless it
        holds this one already (*known*: the version its health reported)."""
        if not self._port:
            return False
        from captain_claw.model_relay.access import token_hash

        snapshot = await asyncio.to_thread(self._snapshot)
        snapshot.setdefault("agents", {})[token_hash(self._caller)] = {
            "slug": DECK_SLUG, "owner": "", "endpoints": None}
        snapshot["version"] = snapshot_version(snapshot)
        if known is not None and known == snapshot["version"]:
            return True
        try:
            async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
                r = await client.put(f"http://{_HOST}:{self._port}/control/snapshot",
                                     headers={"Authorization": f"Bearer {self._control_token()}"},
                                     content=json.dumps(snapshot).encode(),
                                     )
        except httpx.HTTPError as exc:
            log.warning("Model relay: couldn't send it the agents", error=str(exc))
            return False
        if r.status_code != 200:
            log.warning("Model relay refused the agents' snapshot", status=r.status_code)
            return False
        return True

    def _use_here(self, on: bool) -> None:
        """Flight Deck's own model calls: through the relay while the switch is
        on and the relay has its list, else LiteLLM in this process."""
        from captain_claw.llm import relay_client

        if on and self._port:
            relay_client.use(self.url(), self.token(), self._caller)
        else:
            relay_client.use(None)

    def agents_changed(self) -> None:
        """An agent started or its record changed: send the snapshot soon (from
        any thread), not at the next watch."""
        loop, wake = self._loop, self._wake
        if loop is None or wake is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:
            pass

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
                self._use_here(False)
                return
            health = await self._health(self._port) if self._port else None
            if health:
                self._failures = 0
                listed = await self.push_snapshot(known=str(health.get("snapshot") or ""))
                self._use_here(on and listed)
                return
            # Flight Deck's own calls keep going to the relay's address while it
            # restarts (the stand-in waits for it, as agents' calls do).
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
                self._use_here(on and await self.push_snapshot())
            except Exception as exc:  # noqa: BLE001 — agents call LiteLLM themselves meanwhile
                self._use_here(False)
                self._failures += 1
                self._retry_at = time.monotonic() + min(300.0, 5.0 * 2 ** min(self._failures, 6))
                self.last_error = str(exc)
                log.warning("Model relay not started", error=str(exc), failures=self._failures)

    async def _stop_locked(self) -> None:
        self._use_here(False)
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
        wake = self._wake
        assert wake is not None
        while True:
            try:
                await asyncio.wait_for(wake.wait(), timeout=_WATCH_EVERY)
                await asyncio.sleep(0.2)  # a burst of starts sends once
            except TimeoutError:
                pass
            wake.clear()
            try:
                await self.ensure()
            except Exception:  # noqa: BLE001 — the next round tries again
                log.warning("Model relay watch failed", exc_info=True)

    def start_watching(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._wake is None:
            self._wake = asyncio.Event()
        if self._task is None or self._task.done():
            self._task = self._loop.create_task(self._watch())

    async def detach(self) -> None:
        """Flight Deck is stopping: stop watching, leave the relay running."""
        self._use_here(False)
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


async def start(data_dir: Path, in_use: Callable[[], bool] | None = None,
                snapshot: Callable[[], dict[str, Any]] | None = None) -> Relay:
    """From Flight Deck's start, before its agents are started again: the relay
    is up (or found) first, so they get its address."""
    global _RELAY
    relay = _RELAY = Relay(data_dir, in_use, snapshot)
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


def agents_changed() -> None:
    if _RELAY is not None:
        _RELAY.agents_changed()


async def shutdown() -> None:
    if _RELAY is not None:
        await _RELAY.detach()
