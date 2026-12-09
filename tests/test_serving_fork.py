"""Serving decks, forked start (P9 of docs/serving-closed-agents-plan.md).

On Linux a serving deck forks each served user's process from one parent that
imported Captain once (captain_claw/serving_fork.py, flight_deck/serving_forker.py).

Everywhere: paths that come from HOME or the template are worked out when
used, so nothing a parent imported keeps its HOME or template; what other
packages set from HOME moves to the child's; the child confines itself with
the launcher's own flags; with no parent, the deck starts a plain process.

On Linux with Landlock ABI 4+ (skipped elsewhere, macOS included):
- a forked child is sandboxed as a launched process is;
- two forked users each get their own template's personality, write only
  their own home, and their model calls work.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path, PurePath

import pytest

from captain_claw import serving, serving_fork
from captain_claw.flight_deck import serving_deck, serving_forker, xtool_launch

ROOT = Path(__file__).resolve().parents[1]
READY = sys.platform.startswith("linux") and serving_deck.sandbox_ready(xtool_launch.probe())


def _py_env(**extra: str) -> dict[str, str]:
    """A child Python's environment that imports this checkout."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8",
           "PYTHONPATH": str(ROOT), **extra}
    return env


# ── Paths worked out when used ───────────────────────────────────────


def test_lazy_paths_follow_home_and_template(monkeypatch, tmp_path):
    from captain_claw import cognitive_mode, config, lessons, personality

    monkeypatch.setenv("HOME", str(tmp_path / "one"))
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    assert personality.PERSONALITY_PATH == tmp_path / "one" / ".captain-claw" / "personality.md"
    assert config.DEFAULT_DB_PATH == tmp_path / "one" / ".captain-claw" / "sessions.db"
    monkeypatch.setenv("HOME", str(tmp_path / "two"))
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(tmp_path / "t"))
    template = (tmp_path / "t").resolve()
    assert personality.PERSONALITY_PATH == template / ".captain-claw" / "personality.md"
    assert cognitive_mode.MODE_PATH == template / ".captain-claw" / "cognitive_mode.txt"
    assert lessons.PATH == template / ".captain-claw" / "lessons.json"
    assert personality._USER_PERSONALITIES_DIR == tmp_path / "two" / ".captain-claw" / "personalities"
    assert config.Config().session.path == str(tmp_path / "two" / ".captain-claw" / "sessions.db")


def test_a_lazy_path_acts_as_the_path(tmp_path, monkeypatch):
    where = {"p": tmp_path / "a"}
    lazy = serving.LazyPath(lambda: where["p"])
    (lazy / "f.txt").parent.mkdir()
    (lazy / "f.txt").write_text("x", encoding="utf-8")
    with open(lazy / "f.txt", encoding="utf-8") as fh:
        assert fh.read() == "x"
    assert lazy.is_dir() and lazy.name == "a" and os.fspath(lazy) == str(tmp_path / "a")
    assert Path(lazy) == tmp_path / "a" and tmp_path / "a" == lazy and hash(lazy) == hash(tmp_path / "a")
    assert f"{lazy}" == str(tmp_path / "a") and (lazy or None) is lazy
    where["p"] = tmp_path / "b"
    assert str(lazy / "f.txt") == str(tmp_path / "b" / "f.txt")   # worked out again
    with pytest.raises(AttributeError):
        lazy.__no_such__   # noqa: B018


def test_after_the_parents_imports_nothing_holds_its_home_or_template(tmp_path):
    """The parent's imports (serving_fork.prepare), then a child's HOME and
    template: no Captain module value holds the parent's; after move_paths,
    no module's at all; the lazy ones give the child's."""
    parent_home, parent_t = tmp_path / "parent-home", tmp_path / "parent-template"
    child_home, child_t = tmp_path / "child-home", tmp_path / "child-template"
    for folder in (parent_home, parent_t, child_home, child_t):
        folder.mkdir()
    script = textwrap.dedent("""
        import json, os, sys
        from pathlib import PurePath
        from captain_claw import serving, serving_fork
        parent_env = dict(os.environ)
        report = serving_fork.prepare()
        marks = (os.environ["HOME"], os.environ["CLAW_TEMPLATE_DIR"])

        def hit(v):
            return isinstance(v, (str, PurePath)) and any(m in str(v) for m in marks)

        def held(only_captain):
            found = []
            for name, mod in list(sys.modules.items()):
                if mod is None or name in ("__main__", "__mp_main__", "os", "sys", "posix"):
                    continue
                if only_captain and not name.startswith("captain_claw"):
                    continue
                try:
                    items = list(vars(mod).items())
                except TypeError:
                    continue
                for attr, val in items:
                    if attr.startswith("__"):
                        continue
                    vals = [val]
                    if isinstance(val, dict) and len(val) < 500:
                        vals += list(val.keys()) + list(val.values())
                    elif isinstance(val, (list, tuple, set, frozenset)) and len(val) < 500:
                        vals += list(val)
                    if any(hit(v) for v in vals):
                        found.append(f"{name}.{attr}")
            return found

        captain = held(True)
        child = {"HOME": sys.argv[1], "TMPDIR": sys.argv[1], "CLAW_TEMPLATE_DIR": sys.argv[2],
                 "PATH": os.environ["PATH"]}
        os.environ.clear()
        os.environ.update(child)
        moved = serving_fork.move_paths(serving_fork.moves(parent_env, child))
        lazy = {f"{name}.{attr}": str(v) for name, mod in list(sys.modules.items())
                if name.startswith("captain_claw") for attr, v in list(vars(mod).items())
                if isinstance(v, serving.LazyPath)}
        os.environ.update({"HOME": parent_env["HOME"], "CLAW_TEMPLATE_DIR": parent_env["CLAW_TEMPLATE_DIR"]})
        after = held(False)
        print(json.dumps({"captain": captain, "after": after, "moved": moved, "lazy": lazy,
                          "failed": report["failed"], "modules": report["modules"]}))
    """)
    done = subprocess.run([sys.executable, "-c", script, str(child_home), str(child_t)], capture_output=True,
                          text=True, timeout=300, cwd=str(parent_home),
                          env=_py_env(HOME=str(parent_home), TMPDIR=str(parent_home),
                                      CLAW_TEMPLATE_DIR=str(parent_t)))
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["captain"] == [], got["captain"]
    assert got["after"] == [], got["after"]
    assert got["failed"] == [] and got["modules"] > 500
    lazy = got["lazy"]
    assert {"captain_claw.personality.PERSONALITY_PATH", "captain_claw.config.DEFAULT_DB_PATH",
            "captain_claw.lessons.PATH", "captain_claw.instructions._PERSONAL_DIR"} <= set(lazy), sorted(lazy)
    child_paths = (str(child_home), str(child_t.resolve()), str(child_t))
    assert all(p.startswith(child_paths) for p in lazy.values()), lazy
    assert lazy["captain_claw.personality.PERSONALITY_PATH"].startswith(str(child_t.resolve()))


def test_other_packages_paths_move_to_the_childs(monkeypatch):
    mod = types.ModuleType("fake_hub_constants")
    mod.HF_HOME = "/parent/home/.cache/huggingface"
    mod.CACHE = PurePath("/parent/home/.cache/huggingface/hub")
    mod.TMP = "/parent/tmp/x"
    mod.ELSEWHERE = "/parent/homework"          # not under the parent's HOME
    mod.SAME = "/parent/home"
    mod.DIRS = ["/parent/home/lib", "/usr/lib"]
    mod.FIXED = ("/parent/home/a",)
    held = mod.DIRS
    monkeypatch.setitem(sys.modules, "fake_hub_constants", mod)
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", "/parent/tmp")
    pairs = serving_fork.moves({"HOME": "/parent/home", "TMPDIR": "/parent/tmp/"},
                               {"HOME": "/srv/homes/u1", "TMPDIR": "/srv/homes/u1/.tmp"})
    moved = serving_fork.move_paths(pairs)
    assert tempfile.tempdir is None
    assert mod.HF_HOME == "/srv/homes/u1/.cache/huggingface"
    assert mod.CACHE == PurePath("/srv/homes/u1/.cache/huggingface/hub") and isinstance(mod.CACHE, PurePath)
    assert mod.TMP == "/srv/homes/u1/.tmp/x" and mod.SAME == "/srv/homes/u1"
    assert mod.ELSEWHERE == "/parent/homework"
    assert held is mod.DIRS and mod.DIRS == ["/srv/homes/u1/lib", "/usr/lib"]   # the same list, moved
    assert mod.FIXED == ("/srv/homes/u1/a",)
    assert {"fake_hub_constants.HF_HOME", "fake_hub_constants.CACHE"} <= set(moved)


# ── The launcher's flags, in-process ─────────────────────────────────


def test_the_childs_flags_are_the_launchers(tmp_path):
    home, template, data = tmp_path / "h", tmp_path / "t", tmp_path / "d"
    for folder in (home, template, data):
        folder.mkdir()
    flags = serving_deck.sandbox_flags(sys.executable, home=home, template=template, web_port=24081,
                                       connect=[443, 8080], protected=[data])
    argv = serving_deck.sandbox_command([sys.executable, "-V"], home=home, template=template, web_port=24081,
                                        connect=[443, 8080], protected=[data])
    assert argv[4:4 + len(flags)] == flags and argv[4 + len(flags)] == "--"
    opts, program = xtool_launch.parse(flags)
    assert program == []
    assert opts["strict"] and opts["require"] and opts["unix"] and not opts["no_net"]
    assert opts["rw"] == [str(home)] and opts["bind"] == [24081] and opts["connect"] == [443, 8080]
    assert str(template.resolve()) in opts["ro"] and not any(p.startswith(str(data)) for p in opts["ro"])
    with pytest.raises(xtool_launch.Usage):
        xtool_launch.parse(["--frobnicate"])


def test_the_launcher_still_refuses_what_it_did(capsys):
    assert xtool_launch.main(["--frobnicate", "--", "/bin/true"]) == 2
    assert "unknown argument" in capsys.readouterr().err
    assert xtool_launch.main(["--strict"]) == 2
    assert "nothing to run" in capsys.readouterr().err


def test_no_sandbox_flags_confine_only_the_core_file():
    opts, _ = xtool_launch.parse([])
    assert xtool_launch.confine(opts) is None


# ── The deck's side ──────────────────────────────────────────────────


def test_the_parent_gets_no_key_and_a_folder_of_its_own(tmp_path):
    deck_env = {"PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "OPENAI_API_KEY": "sk-test-not-real",
                "BRAVE_API_KEY": "b", "FD_JWT_SECRET": "j", "FD_SERVING_ENV": "EXTRA_TOKEN", "EXTRA_TOKEN": "e",
                "PYTHONPATH": "/somewhere"}
    env = serving_forker.parent_env(serving_deck.basic_env(deck_env), tmp_path)
    assert {k for k in env if k not in serving_forker.PARENT_ENV} == {
        "PATH", "LANG", "LC_ALL", "HOME", "TMPDIR", "CLAW_TEMPLATE_DIR"}
    root = tmp_path / serving_forker.FOLDER
    assert env["HOME"] == str(root / "home") and env["CLAW_TEMPLATE_DIR"] == str(root / "template")
    assert env["OPENBLAS_NUM_THREADS"] == "1" and env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_a_relay_decks_parent_leaves_the_model_call_out(monkeypatch, tmp_path):
    """Its users' processes call the deck's model relay (R4): the parent
    doesn't load LiteLLM, OpenAI's client or tiktoken for them."""
    from captain_claw.flight_deck import llm_relay

    assert set(serving_fork.MODEL_CALL_MODULES) <= set(serving_fork.entry_modules({}))
    on = serving_fork.entry_modules({serving_fork.RELAY_ENV: "1"})
    assert not set(on) & serving_fork.MODEL_CALL_MODULES
    assert "captain_claw.agent" in on and "model2vec" in on

    monkeypatch.setattr(llm_relay, "agent_env", lambda: {})
    assert serving_fork.RELAY_ENV not in serving_forker.parent_env({"PATH": "/usr/bin"}, tmp_path)
    monkeypatch.setattr(llm_relay, "agent_env", lambda: {"CAPTAIN_LLM_RELAY_URL": "http://127.0.0.1:1"})
    assert serving_forker.parent_env({"PATH": "/usr/bin"}, tmp_path)[serving_fork.RELAY_ENV] == "1"


def test_without_a_parent_there_is_no_fork(monkeypatch, tmp_path):
    monkeypatch.setenv(serving_forker.ENV, "off")
    assert not serving_forker.wanted()
    assert serving_forker.warm(tmp_path, {}) is False and not (tmp_path / serving_forker.FOLDER).exists()
    monkeypatch.setattr(serving_forker, "_parent", None)
    assert serving_forker.start_user(env={}, home=tmp_path, log_file=tmp_path / "l", port=1, sandbox=None) is None
    assert serving_forker.wanted({}) is sys.platform.startswith("linux")


def test_a_parent_that_died_is_dropped(monkeypatch, tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    proc.wait(timeout=30)
    parent = serving_forker._Parent(proc)
    parent.report = {"modules": 1}
    monkeypatch.setattr(serving_forker, "_parent", parent)
    monkeypatch.setattr(serving_forker, "_failed_at", 0.0)
    assert serving_forker.start_user(env={}, home=tmp_path, log_file=tmp_path / "l", port=1, sandbox=None) is None
    assert serving_forker._parent is None and serving_forker._failed_at > 0
    proc.stdin.close()
    proc.stdout.close()


def test_the_parent_answers_a_start_and_refuses_nonsense(tmp_path, monkeypatch):
    """serve() without forking: a missing home and an unknown message get an
    error each, and the loop goes on."""
    lines = [json.dumps({"start": {"env": {}, "home": str(tmp_path / "nope"), "log": "l", "port": 1}, "id": 1}),
             "not json", json.dumps({"stop": 1}), json.dumps({"start": {"home": str(tmp_path)}})]
    said: list[dict] = []
    monkeypatch.setattr(serving_fork, "_say", said.append)
    monkeypatch.setattr(serving_fork.os, "fork", lambda: pytest.fail("forked"))
    serving_fork.serve(iter(line + "\n" for line in lines), {})
    assert said[0] == {"error": "the home isn't a folder", "id": 1}
    assert [("error" in s) for s in said] == [True, True, True, True]
    assert said[3]["error"] == "missing env"


# ── On Linux, for real ───────────────────────────────────────────────

FORK_PROBE = textwrap.dedent("""
    import json, os, socket, sys
    from captain_claw import serving_fork
    cmd = json.loads(sys.argv[1])
    parent_env = dict(os.environ)
    serving_fork.prepare()
    parent_home = os.environ["HOME"]
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            serving_fork.become(cmd, parent_env)
            home, template, data, allowed, refused, own, other = cmd["probe"]
            out = {"pid_is_session_leader": os.getsid(0) == os.getpid(), "env_home": os.environ.get("HOME"),
                   "cwd": os.getcwd(), "stray_env": sorted(set(os.environ) - set(cmd["env"]))}

            def attempt(name, fn):
                try:
                    fn()
                    out[name] = "ok"
                except OSError as exc:
                    out[name] = type(exc).__name__

            def connect(port):
                with socket.create_connection(("127.0.0.1", int(port)), timeout=5):
                    pass

            def bind(port):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", int(port)))

            attempt("read_home", lambda: open(os.path.join(home, "mine.txt")).read())
            attempt("write_home", lambda: open(os.path.join(home, "new.txt"), "w").write("x"))
            attempt("read_template", lambda: open(os.path.join(template, "config.yaml")).read())
            attempt("write_template", lambda: open(os.path.join(template, "x.txt"), "w").write("x"))
            attempt("read_deck_data", lambda: open(os.path.join(data, "secret.txt")).read())
            attempt("list_other_home", lambda: os.listdir(other))
            attempt("list_parents_home", lambda: os.listdir(parent_home))
            attempt("write_tmp", lambda: open(f"/tmp/fork-probe-{os.getpid()}", "w").write("x"))
            attempt("read_other_proc", lambda: open("/proc/1/environ", "rb").read())
            attempt("read_own_proc", lambda: open("/proc/self/status").read())
            attempt("unix_socket", lambda: socket.socket(socket.AF_UNIX).close())
            attempt("socketpair", lambda: [s.close() for s in socket.socketpair()])
            attempt("connect_allowed", lambda: connect(allowed))
            attempt("connect_refused", lambda: connect(refused))
            attempt("bind_own", lambda: bind(own))
            attempt("bind_other", lambda: bind(refused))
            attempt("signal_parent", lambda: os.kill(os.getppid(), 0))
            print("PROBE " + json.dumps(out), flush=True)
        except BaseException as exc:
            print("FAILED", type(exc).__name__, exc, flush=True)
            code = 1
        os._exit(code)
    _, status = os.waitpid(pid, 0)
    sys.exit(os.waitstatus_to_exitcode(status))
""")


def _listener() -> socket.socket:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    return s


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not READY, reason="needs Linux with Landlock ABI 4+ on x86_64 or aarch64")
def test_on_linux_a_forked_child_is_sandboxed_as_a_launched_one(tmp_path):
    data = tmp_path / "fd-data"
    home, other = data / "homes" / "helper" / "abc", data / "homes" / "helper" / "xyz"
    template = data / "templates" / "helper" / "v1"
    parent_home = data / serving_forker.FOLDER / "home"
    for folder in (home, other, template, parent_home):
        folder.mkdir(parents=True)
    (home / "mine.txt").write_text("mine")
    (template / "config.yaml").write_text("model: {}\n")
    (data / "secret.txt").write_text("the deck's")
    listeners = [_listener(), _listener()]
    allowed, refused = (s.getsockname()[1] for s in listeners)
    own = _free_port()
    flags = serving_deck.sandbox_flags(sys.executable, home=home, template=template, web_port=own,
                                       connect=[allowed], protected=[data])
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "TMPDIR": str(home),
           "CLAW_TEMPLATE_DIR": str(template), "LANG": "C.UTF-8"}
    log = data / "child.log"
    cmd = {"env": env, "home": str(home), "log": str(log), "port": own, "sandbox": flags,
           "probe": [str(home), str(template), str(data), allowed, refused, own, str(other)]}
    try:
        done = subprocess.run([sys.executable, "-c", FORK_PROBE, json.dumps(cmd)], capture_output=True, text=True,
                              timeout=300, cwd=str(parent_home),
                              env=_py_env(HOME=str(parent_home), TMPDIR=str(parent_home),
                                          CLAW_TEMPLATE_DIR=str(data / serving_forker.FOLDER / "template"),
                                          **serving_forker.PARENT_ENV))
    finally:
        for s in listeners:
            s.close()
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    assert done.returncode == 0, (done.stderr[-2000:], text[-2000:])
    got = json.loads(text.split("PROBE ", 1)[1].splitlines()[0])
    signals = xtool_launch.landlock_abi() >= 6
    assert got == {
        "pid_is_session_leader": True, "env_home": str(home), "cwd": str(home), "stray_env": [],
        "read_home": "ok", "write_home": "ok", "read_template": "ok", "write_template": "PermissionError",
        "read_deck_data": "PermissionError", "list_other_home": "PermissionError",
        "list_parents_home": "PermissionError", "write_tmp": "PermissionError",
        "read_other_proc": "PermissionError", "read_own_proc": "ok",
        "unix_socket": "PermissionError", "socketpair": "ok",
        "connect_allowed": "ok", "connect_refused": "PermissionError",
        "bind_own": "ok", "bind_other": "PermissionError",
        "signal_parent": "PermissionError" if signals else "ok",
    }, got


class _FakeModel:
    """An OpenAI-compatible model on 127.0.0.1, one path per user (/a/v1,
    /b/v1): answers every call with a short reply, streamed or not, and keeps
    who asked and what the call said."""

    REPLY = "Here is a short answer from the fake model."

    def __init__(self) -> None:
        from aiohttp import web

        self.calls: list[tuple[str, str]] = []
        self.loop = asyncio.new_event_loop()
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.router.add_post("/{who}/v1/chat/completions", self._complete)
        self.runner = web.AppRunner(self.app, access_log=None)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self._sock = sock
        started = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            site = web.SockSite(self.runner, self._sock)
            self.loop.run_until_complete(site.start())
            started.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert started.wait(30)

    async def _complete(self, request):
        from aiohttp import web

        body = await request.json()
        self.calls.append((request.match_info["who"], json.dumps(body.get("messages", []))))
        model, now = body.get("model", "gpt-4o-mini"), int(time.time())
        usage = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
        if not body.get("stream"):
            return web.json_response({
                "id": "chatcmpl-1", "object": "chat.completion", "created": now, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": self.REPLY},
                             "finish_reason": "stop"}], "usage": usage})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for piece, finish in ((self.REPLY, None), ("", "stop")):
            chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": now, "model": model,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": piece} if piece else {},
                                  "finish_reason": finish}]}
            if finish:
                chunk["usage"] = usage
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    def close(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(30)


async def _turn(port: int, token: str, text: str, limit: float = 180) -> str:
    """One message to a user's process and its answer (P0's driver)."""
    import aiohttp

    t0 = time.monotonic()
    seen_thinking, reply = False, ""
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"ws://127.0.0.1:{port}/ws?token={token}", max_msg_size=0) as ws:
            await ws.send_json({"type": "chat", "content": text})
            while time.monotonic() - t0 < limit:
                msg = await ws.receive(timeout=limit)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    raise AssertionError(f"socket {msg.type}")
                data = json.loads(msg.data)
                if data.get("type") == "error":
                    if "busy" in str(data.get("message", "")).lower() and not seen_thinking:
                        await asyncio.sleep(0.5)
                        await ws.send_json({"type": "chat", "content": text})
                        continue
                    raise AssertionError(str(data)[:300])
                if data.get("type") in ("chat_message", "response", "message") and data.get("role") == "assistant":
                    reply = str(data.get("content", ""))
                if data.get("type") == "status":
                    if data.get("status") == "thinking":
                        seen_thinking = True
                    elif data.get("status") == "ready" and seen_thinking and reply:
                        return reply
    raise AssertionError("no answer in time")


def _files(root: Path, skip: list[Path]) -> dict[str, tuple[int, int]]:
    out = {}
    for path in root.rglob("*"):
        if any(path == s or s in path.parents for s in skip) or not path.is_file():
            continue
        st = path.stat()
        out[str(path)] = (st.st_size, st.st_mtime_ns)
    return out


def _wait_port(port: int, pid: int, limit: float = 120) -> None:
    from captain_claw.flight_deck import proc_compat

    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        assert proc_compat.pid_alive(pid), "the user's process ended"
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise AssertionError(f"nothing listens on {port}")


@pytest.mark.skipif(not READY, reason="needs Linux with Landlock ABI 4+ on x86_64 or aarch64")
def test_on_linux_forked_users_get_their_own_template_and_write_only_their_home(tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    from captain_claw.flight_deck import proc_compat

    monkeypatch.delenv(serving_forker.ENV, raising=False)
    model = _FakeModel()
    data = tmp_path / "fd-data"
    fd_port = _free_port()          # no deck listens: calls to it fail, as they may
    users = {}
    cache = Path.home() / ".cache" / "huggingface"
    for who in ("a", "b"):
        template = data / "templates" / f"helper-{who}" / "v1"
        (template / ".captain-claw").mkdir(parents=True)
        (template / "config.yaml").write_text(
            f"model:\n  provider: openai\n  model: gpt-4o-mini\n  base_url: http://127.0.0.1:{model.port}/{who}/v1\n")
        (template / ".captain-claw" / "personality.md").write_text(
            f"# Name\n\nHelper {who.upper()}\n\n# Description\n\nHelps people plan. FORK-CANARY-{who.upper()}\n")
        home = data / "homes" / f"helper-{who}" / f"user-{who}"
        serving_deck.make_home(home)
        (home / serving_deck.TMP_DIR).mkdir()
        if cache.is_dir():   # the memory model, as a first start leaves it
            shutil.copytree(cache, home / ".cache" / "huggingface")
        port = _free_port()
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": str(home),
               "TMPDIR": str(home / serving_deck.TMP_DIR), "CLAW_TEMPLATE_DIR": str(template),
               "CLAW_WEB__AUTH_TOKEN": f"tok-{who}", "FD_URL": f"http://127.0.0.1:{fd_port}",
               "FD_OWNER_ID": f"user-{who}", "FD_AGENT_SLUG": f"srv-{who}", "FD_AGENT_SHARED_SECRET": "s",
               "OPENAI_API_KEY": "sk-test-not-real", "CLAW_CONFINE": "user", "CLAW_CONFINE_HOME": str(home),
               "CLAW_CONFINE_WORKSPACE": str(home / "workspace"), "HF_HUB_OFFLINE": "1"}
        flags = serving_deck.sandbox_flags(sys.executable, home=home, template=template, web_port=port,
                                           connect=[model.port, fd_port], protected=[data])
        users[who] = {"home": home, "template": template, "port": port, "env": env, "flags": flags}
    pids: list[int] = []
    try:
        basics = serving_deck.basic_env(os.environ)
        if os.environ.get("PYTHONPATH"):
            basics["PYTHONPATH"] = os.environ["PYTHONPATH"]
        assert serving_forker.warm(data, basics)
        deadline = time.monotonic() + 300
        while not serving_forker.ready() and time.monotonic() < deadline:
            assert serving_forker.status()["running"], (data / serving_forker.FOLDER / "parent.log").read_text()
            time.sleep(0.2)
        report = serving_forker.status()["report"]
        assert serving_forker.ready() and report["threads"] == 1 and not report["event_loop"], report
        parent_pid = serving_forker.status()["pid"]
        with open(f"/proc/{parent_pid}/environ", "rb") as fh:
            names = {item.split(b"=", 1)[0].decode() for item in fh.read().split(b"\0") if item}
        assert not any(("KEY" in n or "SECRET" in n or "TOKEN" in n) for n in names), names

        skip = [users["a"]["home"], users["b"]["home"], data / "serving-logs",
                data / serving_forker.FOLDER / "parent.log"]
        before = _files(data, skip)
        for who, u in users.items():
            log_dir = data / "serving-logs" / f"srv-{who}"
            log_dir.mkdir(parents=True)
            pid = serving_forker.start_user(env=u["env"], home=u["home"], log_file=log_dir / "process.log",
                                            port=u["port"], sandbox=u["flags"])
            assert pid, f"no fork for {who}"
            pids.append(pid)
            u["pid"], u["log"] = pid, log_dir / "process.log"
        for who, u in users.items():
            try:
                _wait_port(u["port"], u["pid"])
            except AssertionError:
                raise AssertionError(u["log"].read_text(encoding="utf-8")[-3000:])
        for who, u in users.items():
            reply = asyncio.run(_turn(u["port"], f"tok-{who}", "Can you help me plan next week?"))
            assert _FakeModel.REPLY in reply

        for who, mine, theirs in (("a", "FORK-CANARY-A", "FORK-CANARY-B"), ("b", "FORK-CANARY-B", "FORK-CANARY-A")):
            calls = [text for asked, text in model.calls if asked == who]
            assert calls, f"no model call from {who}"
            assert any(mine in text for text in calls), f"{who}'s personality never reached the model"
            assert not any(theirs in text for text in calls)
            assert (users[who]["home"] / ".captain-claw" / "sessions.db").is_file()
        assert _files(data, skip) == before     # nothing outside the two homes changed
    finally:
        for pid in pids:
            proc_compat.terminate(pid)
        for pid in pids:
            for _ in range(50):
                if not proc_compat.pid_alive(pid):
                    break
                time.sleep(0.1)
            if proc_compat.pid_alive(pid):
                proc_compat.kill(pid)
        serving_forker.stop()
        model.close()


@pytest.mark.skipif(not READY, reason="needs Linux with Landlock ABI 4+ on x86_64 or aarch64")
def test_on_linux_a_users_process_restarts_on_its_port_at_once(tmp_path, monkeypatch):
    """P0's restart bug (§4): a stop leaves the port in TIME_WAIT, and the
    process started right after must still get it, in its sandbox."""
    from captain_claw.flight_deck import proc_compat

    monkeypatch.delenv(serving_forker.ENV, raising=False)
    data = tmp_path / "fd-data"
    template = data / "templates" / "helper" / "v1"
    template.mkdir(parents=True)
    (template / "config.yaml").write_text("model:\n  provider: openai\n  model: gpt-4o-mini\n")
    home = data / "homes" / "helper" / "user-a"
    serving_deck.make_home(home)
    (home / serving_deck.TMP_DIR).mkdir()
    port = _free_port()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": str(home),
           "TMPDIR": str(home / serving_deck.TMP_DIR), "CLAW_TEMPLATE_DIR": str(template),
           "CLAW_WEB__AUTH_TOKEN": "tok-a", "OPENAI_API_KEY": "sk-test-not-real", "HF_HUB_OFFLINE": "1"}
    flags = serving_deck.sandbox_flags(sys.executable, home=home, template=template, web_port=port, connect=[],
                                       protected=[data])
    log_dir = data / "serving-logs" / "srv-a"
    log_dir.mkdir(parents=True)
    pids: list[int] = []

    def start() -> int:
        pid = serving_forker.start_user(env=env, home=home, log_file=log_dir / "process.log", port=port,
                                        sandbox=flags)
        assert pid
        pids.append(pid)
        try:
            _wait_port(port, pid, limit=60)
        except AssertionError:
            raise AssertionError((log_dir / "process.log").read_text(encoding="utf-8")[-3000:])
        return pid

    try:
        basics = serving_deck.basic_env(os.environ)
        if os.environ.get("PYTHONPATH"):
            basics["PYTHONPATH"] = os.environ["PYTHONPATH"]
        assert serving_forker.warm(data, basics)
        deadline = time.monotonic() + 300
        while not serving_forker.ready() and time.monotonic() < deadline:
            time.sleep(0.2)
        first = start()
        client = socket.create_connection(("127.0.0.1", port), timeout=5)   # open when it stops
        proc_compat.terminate(first)
        for _ in range(100):
            if not proc_compat.pid_alive(first):
                break
            time.sleep(0.1)
        assert not proc_compat.pid_alive(first)
        client.settimeout(5)
        assert client.recv(1) == b""     # it closed first: its side is in TIME_WAIT now
        client.close()
        with socket.socket() as probe, pytest.raises(OSError):
            probe.bind(("127.0.0.1", port))   # the strict probe the agent used to trust
        second = start()
        assert proc_compat.pid_alive(second)
    finally:
        for pid in pids:
            if proc_compat.pid_alive(pid):
                proc_compat.kill(pid)
        serving_forker.stop()
