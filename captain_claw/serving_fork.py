"""Forked start of served users' processes (docs/serving-closed-agents-plan.md §6.10, P9).

Linux only. A serving deck starts one parent (``flight_deck/serving_forker.py``)::

    python -E -s -m captain_claw.serving_fork

in an environment of its own: an empty home and template, no keys, no user's
data. The parent imports Captain (:data:`ENTRY_MODULES`) and then only forks.
Each child becomes one user's process, sharing the parent's memory pages until
it writes to them: about a quarter of a plain process's memory per active
user, and a start in under a second (§4).

The deck talks to the parent on its stdin and stdout, one JSON object a line::

    ← {"ready": {...}}                 once, after the imports
    → {"start": {"env": {...}, "home": "...", "log": "...", "port": N,
                 "sandbox": [launcher flags] | null}}
    ← {"pid": N}   or   {"error": "..."}

A child:

1. gets its own session; stdin is /dev/null, stdout and stderr its log;
2. gets the user's environment and nothing else, and works in their home;
3. moves what other packages set from the parent's HOME at import (Hugging
   Face's cache) to its user's, and forgets ``tempfile``'s folder. Captain's
   own paths are worked out when used (``serving.LazyPath``);
4. confines itself with the launcher's own code (``xtool_launch.parse`` and
   ``confine``) and the very flags a plain process's launcher gets; when that
   fails, it exits 126 and runs nothing;
5. runs the web server on its port, as ``captain-claw-web --port N`` would.

What the parent must hold to (P0, §4):

* it imports the program, not a list of modules: ``_asyncio`` imported before
  ``asyncio`` leaves asyncio half pure-Python, and every HTTP call in a child
  then fails;
* no threads at fork: ``OPENBLAS_NUM_THREADS=1`` (the deck sets it);
* no native LiteLLM call in it: it reserves itself for forking, so one would
  fail here rather than in a child;
* LiteLLM's price list from its package (``LITELLM_LOCAL_MODEL_COST_MAP``,
  set by the deck): unsandboxed, it would fetch it from the web at import.
"""

from __future__ import annotations

import gc
import json
import os
import signal
import sys
import time
from pathlib import PurePath

# The program and what a user's first turns load: the chat, the agent, the
# model call (LiteLLM and OpenAI's client are most of a process's modules),
# memory's embeddings. Packages, never a private module on its own.
ENTRY_MODULES = (
    "captain_claw.web_server",
    "captain_claw.web.ws_handler",
    "captain_claw.web.chat_handler",
    "captain_claw.web.slash_commands",
    "captain_claw.agent",
    "captain_claw.memory",
    "captain_claw.semantic_memory",
    "captain_claw.personality",
    "captain_claw.cognitive_mode",
    "captain_claw.visualization_style",
    "captain_claw.lessons",
    "captain_claw.lesson_proposals",
    "captain_claw.reflections",
    "captain_claw.task_rephrase",
    "captain_claw.team_up",
    "captain_claw.side_calls",
    "captain_claw.runtime_context",
    "captain_claw.log_redact",
    "captain_claw.safety_guard",
    "captain_claw.next_steps",
    "captain_claw.topic_recall",
    "captain_claw.tool_search",
    "litellm",
    "openai",
    "tiktoken",
    "model2vec",
)

# What the model call loads. A deck that runs the model relay (its users'
# processes call it, and never load these) says so in the parent's environment,
# and the parent leaves them out (docs/agent-without-litellm-plan.md, R4).
MODEL_CALL_MODULES = frozenset({"litellm", "openai", "tiktoken"})
RELAY_ENV = "CAPTAIN_SERVING_FORK_RELAY"


def entry_modules(env: dict[str, str] | None = None) -> tuple[str, ...]:
    on_relay = (os.environ if env is None else env).get(RELAY_ENV) == "1"
    return tuple(m for m in ENTRY_MODULES if not (on_relay and m in MODEL_CALL_MODULES))

# Module values never moved to a child's paths: the interpreter's own.
_NOT_MOVED = frozenset({"__main__", "__mp_main__", "sys", "os", "posix", "posixpath", "genericpath"})


def _say(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _native_threads() -> int:
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return 0


def _open_fds() -> list[int]:
    try:
        return sorted(int(n) for n in os.listdir("/proc/self/fd") if n.isdigit())
    except OSError:
        return []


def prepare() -> dict:
    """Import the program, reserve this process for forking, freeze what's
    there. What's worth knowing about the result."""
    started = time.monotonic()
    failed = []
    for name in entry_modules():
        try:
            __import__(name)
        except Exception as exc:  # noqa: BLE001 — a child imports it again when it needs it
            failed.append(f"{name}: {type(exc).__name__}: {exc}"[:200])
    if "litellm" in sys.modules:
        try:
            from litellm.rust_bridge.fork_guard import reserve_process_for_forking
        except ImportError:
            pass   # a LiteLLM without the native extension: nothing to guard
        else:
            reserve_process_for_forking("the serving deck's forking parent")
    import asyncio
    import threading

    gc.collect()
    gc.freeze()
    loop = getattr(getattr(asyncio.get_event_loop_policy(), "_local", None), "_loop", None)
    return {
        "seconds": round(time.monotonic() - started, 2),
        "modules": len(sys.modules),
        "failed": failed,
        "threads": threading.active_count(),
        "native_threads": _native_threads(),
        "fds": _open_fds(),
        "event_loop": loop is not None,
        "frozen": gc.get_freeze_count(),
    }


def moves(parent_env: dict[str, str], child_env: dict[str, str]) -> list[tuple[str, str]]:
    """(parent's folder, child's) for HOME, TMPDIR and the template, longest first."""
    out = []
    for name in ("HOME", "TMPDIR", "CLAW_TEMPLATE_DIR"):
        old, new = (parent_env.get(name) or "").rstrip("/"), (child_env.get(name) or "").rstrip("/")
        if old and new and old != new:
            out.append((old, new))
    return sorted(out, key=lambda m: len(m[0]), reverse=True)


def _moved(text: str, pairs: list[tuple[str, str]]) -> str | None:
    for old, new in pairs:
        if text == old or text.startswith(old + "/"):
            return new + text[len(old):]
    return None


def _move_one(val: object, pairs: list[tuple[str, str]]) -> object | None:
    """*val* pointed at the child's folders, or None when nothing in it moves."""
    if isinstance(val, (str, PurePath)):
        new = _moved(str(val), pairs)
        if new is None:
            return None
        return type(val)(new) if isinstance(val, PurePath) else new
    if isinstance(val, (list, tuple)) and 0 < len(val) < 500 and all(isinstance(v, (str, PurePath)) for v in val):
        items = [_move_one(v, pairs) for v in val]
        if all(v is None for v in items):
            return None
        return [old if v is None else v for old, v in zip(val, items)]
    return None


def move_paths(pairs: list[tuple[str, str]]) -> list[str]:
    """Point module values other packages set from the parent's HOME, TMPDIR
    or template at import (Hugging Face's cache folders) to this child's:
    strings and paths at a module's top level, and lists and tuples of them.
    Captain's own are worked out when used and are none of these. What was
    moved."""
    import tempfile

    tempfile.tempdir = None   # worked out again, from this child's TMPDIR
    done = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name in _NOT_MOVED:
            continue
        try:
            items = list(vars(mod).items())
        except TypeError:
            continue
        for name, val in items:
            if name.startswith("__"):
                continue
            new = _move_one(val, pairs)
            if new is None:
                continue
            try:
                if isinstance(val, list):
                    val[:] = new   # whoever else holds this list sees the move too
                else:
                    setattr(mod, name, tuple(new) if isinstance(val, tuple) else new)
            except Exception:  # noqa: BLE001 — a read-only attribute stays
                continue
            done.append(f"{mod_name}.{name}")
    return done


class Refused(RuntimeError):
    """The sandbox couldn't be set up: the process must not run."""


def become(cmd: dict, parent_env: dict[str, str]) -> None:
    """In a freshly forked child: become the user's process, up to running
    it (steps 1-4 of the module's doc). Raises :class:`Refused` when the
    sandbox couldn't be set up."""
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)   # it runs subprocesses and waits for them
    os.setsid()
    log = os.open(cmd["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.close(null)
    os.close(log)
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115
    sys.stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8")
    sys.stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8")
    env = {str(k): str(v) for k, v in (cmd.get("env") or {}).items()}
    os.environ.clear()
    os.environ.update(env)
    os.chdir(cmd["home"])
    move_paths(moves(parent_env, env))
    from captain_claw.flight_deck import xtool_launch

    # No sandbox flags only when the deck runs without one (FD_SERVING_SANDBOX=off).
    opts, _program = xtool_launch.parse(list(cmd.get("sandbox") or []))
    refused = xtool_launch.confine(opts)
    if refused:
        raise Refused(refused)


def _child(cmd: dict, parent_env: dict[str, str]) -> None:
    """Become the user's process and run it (never returns)."""
    code = 1
    try:
        become(cmd, parent_env)
        sys.argv = ["captain-claw-web", "--port", str(int(cmd["port"]))]
        from captain_claw.web_server import main

        main()
        code = 0
    except Refused as exc:
        print(f"serving_fork: {exc}", file=sys.stderr, flush=True)
        code = 126
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException as exc:  # noqa: BLE001 — anything at all ends this process, never the parent's loop
        try:
            print(f"serving_fork: the process failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        os._exit(code)


def _start(cmd: dict, parent_env: dict[str, str]) -> dict:
    for key in ("env", "home", "log", "port"):
        if key not in cmd:
            return {"error": f"missing {key}"}
    if not os.path.isdir(str(cmd["home"])):
        return {"error": "the home isn't a folder"}
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        _child(cmd, parent_env)   # never returns
    return {"pid": pid}


def serve(stdin, parent_env: dict[str, str]) -> None:
    """Answer the deck until it closes our stdin."""
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        msg = None
        try:
            msg = json.loads(line)
            cmd = msg.get("start") if isinstance(msg, dict) else None
            reply = _start(cmd, parent_env) if isinstance(cmd, dict) else {"error": "unknown message"}
        except Exception as exc:  # noqa: BLE001 — one bad message never ends the parent
            reply = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if isinstance(msg, dict) and "id" in msg:
            reply["id"] = msg["id"]
        _say(reply)


def main() -> int:
    if not hasattr(os, "fork") or not sys.platform.startswith("linux"):
        _say({"error": "forked start runs on Linux only"})
        return 2
    parent_env = dict(os.environ)
    try:
        ready = prepare()
    except Exception as exc:  # noqa: BLE001 — e.g. a native LiteLLM call already ran here
        _say({"error": f"{type(exc).__name__}: {exc}"[:500]})
        return 1
    # Children reap themselves: the deck watches them by pid.
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    _say({"ready": ready})
    serve(sys.stdin, parent_env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
