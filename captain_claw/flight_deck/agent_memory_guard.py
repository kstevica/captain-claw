"""Flight Deck's memory guard: an agent whose memory climbs past a limit is
restarted, and its owner is told.

Agents run as processes of the deck, and on a server they usually share one
memory budget with it: one agent reading a huge upload can take the deck and
every other agent down with it when the kernel runs out. Every few seconds the
guard measures each process agent's memory — its own process and every program
it started (a browser, a script) — and when that goes over the limit:

* it restarts the agent (its whole process tree ends: what grew is gone), and
* tells the owner on their Line (the bell's Needs you, and their phones as
  they set it up), and puts the same note into the agent's own chat, where the
  agent keeps it as context and the owner sees why its last job stopped.

One look over the limit can be a moment's peak: the guard acts on two looks in
a row, or at once when the agent is already ``SURGE`` times over it. An agent
that climbs back over ``MAX_RESTARTS`` times within ``RESTART_WINDOW_S`` (it
picks the same job up again, say) is left off instead, and its owner is told
to start it again when ready.

The limit is an admin's (Settings → Agents; system config
``agent_memory_limit_mb``): 0 = automatic — a quarter of the server's memory,
at least ``AUTO_MIN_MB``, off if it can't be read — -1 = off, otherwise
that many MB.
``FD_AGENT_MEMORY_LIMIT_MB`` overrides it for a deck (operators, tests) and
``FD_AGENT_MEMORY_TICK_S`` sets how often it looks.

Docker agents are left alone (their container has a limit of its own).
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

AUTO = 0
OFF = -1
AUTO_SHARE = 0.25
AUTO_MIN_MB = 1024
# The smallest limit an admin can set: an agent at rest uses 100–300 MB.
MIN_LIMIT_MB = 512
MAX_LIMIT_MB = 1024 * 1024
# This far over the limit: restart at the first look, not the second.
SURGE = 1.5
OVER_LOOKS = 2
MAX_RESTARTS = 3
RESTART_WINDOW_S = 3600.0
# How long a restarted agent gets to answer before its note is given up on.
ANSWER_TIMEOUT_S = 120.0
SOURCE = "Memory guard"


def _srv():
    # Lazy: server.py imports this module.
    from captain_claw.flight_deck import server

    return server


# ── The limit ─────────────────────────────────────────────────────────


_host_mb: int | None = None


def host_memory_mb() -> int:
    """The server's memory in MB (0 when it can't be read)."""
    global _host_mb
    if _host_mb is None:
        try:
            if sys.platform == "darwin":
                import subprocess

                out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
                _host_mb = int(out.stdout.strip()) // (1024 * 1024)
            else:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            _host_mb = int(line.split()[1]) // 1024
                            break
        except Exception:  # noqa: BLE001
            pass
        _host_mb = _host_mb or 0
    return _host_mb


def auto_limit_mb(host_mb: int | None = None) -> int:
    """Automatic: a quarter of the server's memory, at least ``AUTO_MIN_MB``;
    0 (off) when the server's memory can't be read — a guess could restart
    agents that are fine."""
    host = host_memory_mb() if host_mb is None else host_mb
    if host <= 0:
        return 0
    return max(AUTO_MIN_MB, int(host * AUTO_SHARE))


def resolve_limit(setting: Any, host_mb: int | None = None) -> int:
    """MB an agent may use for a setting (0 = automatic, -1 = off); 0 when off."""
    try:
        value = int(setting)
    except (TypeError, ValueError):
        value = AUTO
    if value == AUTO:
        return auto_limit_mb(host_mb)
    if value < 0:
        return 0
    return max(MIN_LIMIT_MB, value)


def _env_setting() -> int | None:
    raw = os.environ.get("FD_AGENT_MEMORY_LIMIT_MB", "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


async def limit_mb() -> int | None:
    """The limit now, in MB: 0 when the guard is off, None when the setting
    couldn't be read (nothing is done then)."""
    env = _env_setting()
    if env is not None:
        return resolve_limit(env)
    try:
        from captain_claw.flight_deck.admin_routes import _load_system_config
        from captain_claw.flight_deck.auth import get_db

        cfg = _load_system_config(await get_db().get_system_setting("fd:system-config"))
    except Exception:  # noqa: BLE001
        return None
    return resolve_limit(cfg.get("agent_memory_limit_mb", AUTO))


# ── Measuring ─────────────────────────────────────────────────────────


@dataclass(slots=True)
class Tree:
    """One agent's processes at one look."""
    slug: str
    pid: int
    own_mb: float
    total_mb: float
    # (pid, command) of everything it started, to end what's left after a stop.
    others: list[tuple[int, str]] = field(default_factory=list)


def measure(slug: str, pid: int, by_pid: dict[int, dict], children: dict[int, list[int]],
            skip: set[int] | frozenset[int] = frozenset()) -> Tree | None:
    """``pid``'s tree in a ``ps`` snapshot (system_routes); None if it's gone.
    ``skip``: other agents' pids — an agent another one started stands alone."""
    if pid not in by_pid:
        return None
    own = float(by_pid[pid].get("rss_mb") or 0)
    total = own
    others: list[tuple[int, str]] = []
    queue, seen = list(children.get(pid, [])), {pid}
    while queue:
        child = queue.pop()
        if child in seen or child in skip or child not in by_pid:
            continue
        seen.add(child)
        info = by_pid[child]
        total += float(info.get("rss_mb") or 0)
        others.append((child, str(info.get("command") or "")))
        queue.extend(children.get(child, []))
    return Tree(slug, pid, own, total, others)


# ── Deciding ──────────────────────────────────────────────────────────


@dataclass(slots=True)
class Watch:
    over: int = 0
    restarts: deque = field(default_factory=deque)


_watch: dict[str, Watch] = {}
# Being restarted (or stopped) right now: not looked at until done.
_busy: set[str] = set()
_tasks: set[asyncio.Task] = set()


def verdict(total_mb: float, limit: int, watch: Watch, now: float) -> str:
    """What to do about an agent at ``total_mb``: "ok", "restart" or "stop"."""
    if total_mb <= limit:
        watch.over = 0
        return "ok"
    watch.over += 1
    if watch.over < OVER_LOOKS and total_mb < limit * SURGE:
        return "ok"
    watch.over = 0
    while watch.restarts and now - watch.restarts[0] > RESTART_WINDOW_S:
        watch.restarts.popleft()
    if len(watch.restarts) >= MAX_RESTARTS:
        return "stop"
    watch.restarts.append(now)
    return "restart"


def gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{int(round(mb))} MB"


async def tick(now: float | None = None, snapshot: Any = None) -> dict[str, str]:
    """One look at every running process agent; what was done, by slug."""
    limit = await limit_mb()
    if not limit:
        if limit == 0:
            _watch.clear()
        return {}
    now = time.monotonic() if now is None else now
    if snapshot is None:
        from captain_claw.flight_deck import system_routes

        snapshot = await asyncio.to_thread(system_routes._snapshot_processes)
    by_pid, children = snapshot
    srv = _srv()
    registry = srv._load_process_registry()
    pids: dict[int, str] = {}
    for slug, entry in registry.items():
        try:
            pids[int(entry.get("pid") or 0)] = slug
        except (TypeError, ValueError):
            continue
    pids.pop(0, None)
    pids.pop(os.getpid(), None)  # never the deck itself (a registry pointing at it: tests, a mix-up)
    agents = set(pids)
    done: dict[str, str] = {}
    for pid, slug in pids.items():
        if slug in _busy:
            continue
        tree = measure(slug, pid, by_pid, children, skip=agents)
        if tree is None:
            _watch.pop(slug, None)
            continue
        action = verdict(tree.total_mb, limit, _watch.setdefault(slug, Watch()), now)
        if action == "ok":
            continue
        done[slug] = action
        _busy.add(slug)
        task = asyncio.create_task(_act(slug, dict(registry[slug]), tree, limit, action))
        _tasks.add(task)
        task.add_done_callback(_tasks.discard)
    for slug in list(_watch):
        if slug not in registry:
            _watch.pop(slug, None)
    return done


# ── Acting ────────────────────────────────────────────────────────────


def _end_leftovers(tree: Tree) -> int:
    """End what the agent started that outlived it (same pid, same command)."""
    from captain_claw.flight_deck import proc_compat, system_routes

    if not tree.others:
        return 0
    by_pid, _ = system_routes._snapshot_processes()
    left = [pid for pid, command in tree.others if by_pid.get(pid, {}).get("command") == command]
    for pid in left:
        proc_compat.terminate(pid)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and any(proc_compat.pid_alive(p) for p in left):
        time.sleep(0.3)
    for pid in left:
        if proc_compat.pid_alive(pid):
            proc_compat.kill(pid)
    return len(left)


# The agents this guard ended a moment ago: slug → (when, memory used, the limit, restart | stop). Whoever was
# waiting on one (a request from the person's Mac, a chat) can say why its connection closed.
_ended: dict[str, tuple[float, float, int, str]] = {}


def ended_lately(slug: str, within: float = 90.0, now: float | None = None) -> str:
    """Why *slug* went away, in words, when this guard ended it within the last *within* seconds; else ""."""
    hit = _ended.get(slug)
    if not hit or (time.monotonic() if now is None else now) - hit[0] > within:
        return ""
    _, used, limit, action = hit
    again = ("the deck restarted it" if action == "restart" else "the deck stopped it")
    return (f"The agent was using {gb(used)} of memory (the limit is {gb(limit)}), so {again} in the middle of this. "
            "What it had done up to then stays done; what it was doing was stopped. "
            + ("Ask again to go on." if action == "restart" else "Start it again in Flight Deck, then ask again."))


async def _act(slug: str, entry: dict, tree: Tree, limit: int, action: str) -> None:
    srv = _srv()
    name = str(entry.get("name") or slug)
    _ended[slug] = (time.monotonic(), tree.total_mb, limit, action)
    log.warning("memory guard: agent over its memory limit", slug=slug, action=action,
                used_mb=round(tree.total_mb), own_mb=round(tree.own_mb), limit_mb=limit)
    started = False
    try:
        from captain_claw.flight_deck import agent_idle

        async with agent_idle._lock(slug):
            await asyncio.to_thread(srv._do_stop_process, slug)
            ended = await asyncio.to_thread(_end_leftovers, tree)
            if ended:
                log.info("memory guard: ended what the agent had started", slug=slug, processes=ended)
            if action == "restart":
                await srv._prime_deck_routes()  # for _withhold_deck_keys
                result = await asyncio.to_thread(srv._do_start_process, slug,
                                                 for_task=bool(entry.get("on_for_task")))
                started = bool(getattr(result, "ok", False))
    except Exception as exc:  # noqa: BLE001
        log.warning("memory guard: restart failed", slug=slug, error=str(exc)[:200])
    finally:
        _busy.discard(slug)
    title, body = notice(name, tree, limit, action if action == "stop" or started else "stopped")
    await _tell_owner(str(entry.get("owner") or ""), slug, title, body)
    if started:
        await _tell_agent(slug, tree, limit)


def notice(name: str, tree: Tree, limit: int, outcome: str) -> tuple[str, str]:
    """The owner's Line item: (title, body). ``outcome``: restart, stop, or
    stopped (a restart that didn't come back up)."""
    split = (f" (its own process {gb(tree.own_mb)}, programs it started {gb(tree.total_mb - tree.own_mb)})"
             if tree.total_mb - tree.own_mb >= 64 else "")
    used = f"{name} was using {gb(tree.total_mb)} of memory{split}, over the {gb(limit)} an agent may use"
    why = ("The deck does this so one agent can't take the server, and every other agent on it, down "
           "when memory runs out.")
    cause = ("Very large files are the usual cause — big spreadsheets, PDFs or web pages; asking for "
             "smaller pieces helps.")
    setting = "An admin sets the limit in Settings → Agents."
    if outcome == "restart":
        return (f"{name} was restarted: it was using too much memory",
                f"{used}, so the deck restarted it. What it was doing at that moment was stopped. "
                f"{why} {cause} {setting}")
    if outcome == "stop":
        return (f"{name} was stopped: it kept using too much memory",
                f"{used} — the {MAX_RESTARTS + 1}th time within an hour, so the deck turned it off instead "
                f"of restarting it again. Start it again when you're ready. {why} {cause} {setting}")
    return (f"{name} was stopped: it was using too much memory",
            f"{used}, so the deck stopped it, and it didn't start again. Start it again when you're "
            f"ready. {why} {setting}")


async def _tell_owner(owner: str, slug: str, title: str, body: str) -> None:
    from captain_claw.flight_deck import line

    await line.post(owner, "agent", title, body, bell_type="agent_memory", source=SOURCE,
                    needs_you=True, ref_type="agent_memory", ref_id=slug)


async def _tell_agent(slug: str, tree: Tree, limit: int) -> None:
    """The note in the restarted agent's own chat, once it answers."""
    from captain_claw.flight_deck import agent_idle, line

    if not await agent_idle._until_it_answers(slug, ANSWER_TIMEOUT_S):
        return
    await line.push_to_agent(slug, {
        "kind": "agent",
        "title": "Restarted: memory use went over the limit",
        "body": (f"This agent was using {gb(tree.total_mb)} of memory (the limit is {gb(limit)}), so the deck "
                 "restarted it, with everything it had started. What it was doing was stopped. Very large "
                 "files (spreadsheets, PDFs, web pages) are the usual cause: work through them in smaller pieces."),
    })


# ── The loop ──────────────────────────────────────────────────────────


def _tick_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("FD_AGENT_MEMORY_TICK_S", "5") or 5))
    except ValueError:
        return 5.0


async def guard_loop(stop_event: asyncio.Event) -> None:
    """Background loop, started from Flight Deck's lifespan."""
    every = _tick_seconds()
    shown: int | None = None
    log.info("memory guard: started", tick_s=every)
    while not stop_event.is_set():
        took = 0.0
        try:
            limit = await limit_mb()
            if limit is not None and limit != shown:
                shown = limit
                log.info("memory guard: limit", limit_mb=limit or "off", host_mb=host_memory_mb())
            start = time.monotonic()
            await tick()
            took = time.monotonic() - start
        except Exception as exc:  # noqa: BLE001
            log.warning("memory guard: tick failed", error=str(exc)[:200])
        try:
            # A deck with thousands of processes takes longer to look at: look less often.
            await asyncio.wait_for(stop_event.wait(), timeout=max(every, took * 20))
        except TimeoutError:
            pass
    log.info("memory guard: stopped")
