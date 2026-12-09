"""Serving decks, isolation (P4 of docs/serving-closed-agents-plan.md).

A served user's process runs in the OS sandbox (Landlock + a seccomp filter,
through the deck's launcher): it reads Captain's code and its template, writes
only its home, reaches the deck and the web on a short list of ports, and opens
no UNIX socket. Its environment is an allowlist, so none of the deck's own
secrets reach it. Google and Microsoft tokens are sealed at rest.

The launcher runs for real only on Linux with Landlock ABI 4+ (the Linux test
skips elsewhere, macOS included); everywhere else the deck's side is checked
with the launcher's arguments, and the seccomp program with a small BPF runner.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from captain_claw.flight_deck import serving_deck

LAUNCHER = Path(serving_deck.__file__).with_name("xtool_launch.py")


def _launcher():
    spec = importlib.util.spec_from_file_location("xtool_launch", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _launcher()
READY = serving_deck.sandbox_ready(L.probe())


def _flags(argv: list[str]) -> dict:
    """The launcher's flags in *argv*, and the program after ``--``."""
    cut = argv.index("--")
    head, program = argv[:cut], argv[cut + 1:]
    out: dict = {"ro": [], "rw": [], "connect": [], "bind": [], "switches": set(), "program": program}
    i = 4   # python -E -s launcher
    while i < len(head):
        flag = head[i]
        if flag in ("--ro", "--rw", "--connect", "--bind"):
            out[flag[2:]].append(head[i + 1])
            i += 2
        else:
            out["switches"].add(flag)
            i += 1
    return out


# ── The UNIX-socket filter ───────────────────────────────────────────


def _run_filter(program, *, arch: int, nr: int, arg0: int = 0) -> int:
    """Classic BPF on a struct seccomp_data, as the kernel runs it."""
    data = struct.pack("<iIQ6Q", nr, arch, 0, arg0, 0, 0, 0, 0, 0)
    acc = pc = 0
    for _ in range(len(program) + 1):
        code, jt, jf, k = program[pc]
        if code == L.BPF_LD_W_ABS:
            acc = struct.unpack_from("<I", data, k)[0]
            pc += 1
        elif code == L.BPF_JEQ_K:
            pc += 1 + (jt if acc == k else jf)
        elif code == L.BPF_JGE_K:
            pc += 1 + (jt if acc >= k else jf)
        elif code == L.BPF_RET_K:
            return k
        else:
            raise AssertionError(f"unknown instruction {code:#x}")
    raise AssertionError("the program never returned")


X86_64, AARCH64, I386, ARM = 0xC000003E, 0xC00000B7, 0x40000003, 0x40000028
DENY = L.RET_ERRNO | L.EACCES


@pytest.mark.parametrize("machine, arch, socket_nr, socketpair_nr, read_nr", [
    ("x86_64", X86_64, 41, 53, 0),
    ("aarch64", AARCH64, 198, 199, 63),
])
def test_the_filter_refuses_unix_sockets_and_nothing_else(machine, arch, socket_nr, socketpair_nr, read_nr):
    program = L.unix_filter_program(machine)
    assert len(program) < 4096 and program[-1][0] == L.BPF_RET_K
    jumps = [(i, jt, jf) for i, (c, jt, jf, _k) in enumerate(program) if c in (L.BPF_JEQ_K, L.BPF_JGE_K)]
    assert jumps and all(jt <= 255 and jf <= 255 and i + 1 + max(jt, jf) < len(program) for i, jt, jf in jumps)
    run = lambda nr, arg0=0, a=arch: _run_filter(program, arch=a, nr=nr, arg0=arg0)  # noqa: E731
    assert run(socket_nr, socket.AF_UNIX) == DENY
    assert run(socket_nr, socket.AF_UNIX | (1 << 32)) == DENY     # the kernel reads an int
    assert run(socket_nr, socket.AF_INET) == L.RET_ALLOW
    assert run(socket_nr, socket.AF_INET6) == L.RET_ALLOW
    assert run(socketpair_nr, socket.AF_UNIX) == L.RET_ALLOW     # asyncio's self-pipe
    assert run(read_nr) == L.RET_ALLOW
    for io_uring in (425, 426, 427):
        assert run(io_uring) == DENY
    other = AARCH64 if arch == X86_64 else X86_64
    for foreign in (other, I386, ARM):
        assert run(socket_nr, socket.AF_UNIX, foreign) == L.RET_KILL_PROCESS
    assert run(socket_nr | 0x40000000, socket.AF_UNIX) == L.RET_KILL_PROCESS   # x32
    # Another architecture's socket number is just another call here.
    assert run(198 if arch == X86_64 else 41, socket.AF_UNIX) == L.RET_ALLOW


def test_strict_runs_nothing_it_cant_hold(tmp_path):
    """``--strict``: where the host can't hold every rule, the program never runs."""
    marker = tmp_path / "ran"
    # Python and the system's folders, to run it at all.
    readable = [p for p in (*serving_deck._SYSTEM_RO, *serving_deck.python_dirs()) if os.path.exists(p)]
    argv = [sys.executable, "-E", "-s", str(LAUNCHER), "--strict", "--no-unix", "--rw", str(tmp_path),
            *[arg for p in readable for arg in ("--ro", p)],
            "--connect", "443", "--", sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if READY:
        assert done.returncode == 0, done.stderr
        assert marker.exists()
    else:
        assert done.returncode == 126
        assert not marker.exists()


def test_the_probe_names_the_unix_filter():
    info = L.probe()
    assert info["unix_filter"] == (sys.platform.startswith("linux") and L.unix_filter_machine() in ("x86_64",
                                                                                                    "aarch64"))


# ── What a user's sandbox holds (the deck's side) ────────────────────


def test_a_users_sandbox_reads_code_and_writes_only_its_home(tmp_path):
    data = tmp_path / "fd-data"
    home = data / "homes" / "helper" / "abc"
    template = data / "templates" / "helper" / "v1"
    for folder in (home, template):
        folder.mkdir(parents=True)
    argv = serving_deck.sandbox_command(["/opt/cc/bin/captain-claw-web", "--port", "24080"], home=home,
                                        template=template, web_port=24080, connect=[25080, 443, 443, 0, 70000],
                                        protected=[data])
    assert argv[:4] == [sys.executable, "-E", "-s", str(LAUNCHER)]
    got = _flags(argv)
    assert got["switches"] == {"--strict", "--no-unix"}
    assert got["rw"] == [str(home)]
    assert got["connect"] == ["25080", "443"]               # once each, real ports only
    assert got["bind"] == ["24080"]                          # its own web port, no other
    assert got["program"] == ["/opt/cc/bin/captain-claw-web", "--port", "24080"]
    ro = got["ro"]
    assert str(template.resolve()) in ro
    assert "/proc/self" in ro and "/usr" in ro and "/opt/cc/bin" in ro
    for code in serving_deck.code_dirs():
        assert code in ro
    assert str(Path(serving_deck.__file__).resolve().parents[1]) in ro      # the captain_claw package…
    assert str(Path(serving_deck.__file__).resolve().parents[2]) not in ro  # …never the folder around it
    held = data.resolve()
    for path in ro:
        assert not (held == Path(path) or Path(path) in held.parents)      # nothing that holds the deck's data


def test_a_grant_that_holds_the_decks_data_is_left_out(tmp_path):
    data = tmp_path / "deck" / "fd-data"
    key = tmp_path / "keys" / "data_key"
    home = data / "homes" / "h"
    home.mkdir(parents=True)
    argv = serving_deck.sandbox_command(["/bin/true"], home=home, template=data / "templates" / "t",
                                        web_port=1, connect=[], protected=[data, key],
                                        read_only=["/", str(tmp_path), str(tmp_path / "deck"), str(data),
                                                   str(tmp_path / "keys"), str(tmp_path / "venv"), ""])
    ro = _flags(argv)["ro"]
    assert str((tmp_path / "venv").resolve()) in ro
    for refused in ("/", tmp_path, tmp_path / "deck", data, tmp_path / "keys"):
        assert str(Path(refused).resolve()) not in ro


def test_a_bare_program_name_is_found_before_the_launcher_runs_it(monkeypatch):
    monkeypatch.setattr(serving_deck.shutil, "which", lambda name: f"/srv/venv/bin/{name}")
    argv = serving_deck.sandbox_command(["captain-claw-web", "--port", "1"], home=Path("/srv/h"),
                                        template=Path("/srv/t"), web_port=1, connect=[], protected=[])
    got = _flags(argv)
    assert got["program"][0] == "/srv/venv/bin/captain-claw-web"
    assert "/srv/venv/bin" in got["ro"]


def test_ports():
    assert serving_deck.endpoint_ports(["https://api.example.test/v1", "http://127.0.0.1:11434",
                                        "http://h.test", "localhost:8081", "", "http://[bad"]) == [443, 11434, 80,
                                                                                                    8081]
    assert serving_deck.extra_ports({"FD_SERVING_SANDBOX_PORTS": "8108, 9000 x 0 8108"}) == [8108, 9000]
    assert serving_deck.extra_ports({}) == []


def test_the_sandbox_is_on_unless_the_deck_says_off(monkeypatch):
    monkeypatch.delenv("FD_SERVING_SANDBOX", raising=False)
    assert serving_deck.sandbox_wanted()
    for value in ("off", "0", "false", "NO"):
        monkeypatch.setenv("FD_SERVING_SANDBOX", value)
        assert not serving_deck.sandbox_wanted()
    monkeypatch.setenv("FD_SERVING_SANDBOX", "on")
    assert serving_deck.sandbox_wanted()
    assert serving_deck.sandbox_ready({"files": True, "network": True, "unix_filter": True})
    for missing in ("files", "network", "unix_filter"):
        assert not serving_deck.sandbox_ready({"files": True, "network": True, "unix_filter": True,
                                               missing: False})


def test_a_users_environment_is_an_allowlist():
    base = {
        "PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HTTPS_PROXY": "http://proxy.test:3128",
        "OPENAI_API_KEY": "sk-model", "BRAVE_API_KEY": "brave", "IMAGE_KEY": "img",
        "FD_SERVING_ENV": "IMAGE_KEY, CLAW_MODEL__MODEL",
        "CLAW_MODEL__MODEL": "deck-setting", "GOOGLE_OAUTH_CLIENT_SECRET": "deck-google",
        "SMTP_PASSWORD": "deck-smtp", "TELEGRAM_BOT_TOKEN": "deck-bot", "ANTHROPIC_API_KEY": "sk-other",
        "FD_DATA_DIR": "/srv/fd-data", "FD_AGENT_SHARED_SECRET": "from-the-base",
    }
    env = serving_deck.process_env(base, keep={"OPENAI_API_KEY"})
    assert env == {"PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                   "HTTPS_PROXY": "http://proxy.test:3128", "OPENAI_API_KEY": "sk-model", "BRAVE_API_KEY": "brave",
                   "IMAGE_KEY": "img"}


# ── A user's process, started by the deck ────────────────────────────


async def _add_user(db, uid: str, role: str = "user", created: str = "2026-01-01T00:00:00Z") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, ?, ?)", (uid, f"{uid}@x.co", uid, role, created, created))
    await db._db.commit()


READY_HOST = {"os": "linux", "landlock": 4, "files": True, "network": True, "signals": False, "unix_filter": True}


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from captain_claw.flight_deck import agent_secret, server
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    await _add_user(db, "mgr", role="admin")
    await _add_user(db, "srv-user")
    data = tmp_path / "fd-data"
    template = data / "templates" / "helper" / "v1"
    template.mkdir(parents=True)
    (template / "config.yaml").write_text(yaml.dump({"model": {
        "provider": "openai", "model": "gpt-test",
        "allowed": [{"provider": "ollama", "model": "small", "base_url": "http://127.0.0.1:11434"}]}}))
    (data / "templates" / "helper" / "current").write_text("v1\n")
    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.delenv("FD_SERVING_SANDBOX", raising=False)
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_PORT", "25999")
    monkeypatch.delenv("FD_INTERNAL_URL", raising=False)
    monkeypatch.delenv("FD_AGENT_SHARED_SECRET", raising=False)
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    agent_secret.reset_cache_for_tests()
    # The deck's own environment: its secrets, its keys, its settings.
    for name, value in {
        "GOOGLE_OAUTH_CLIENT_SECRET": "deck-google", "SMTP_PASSWORD": "deck-smtp",
        "TELEGRAM_BOT_TOKEN": "deck-bot", "OPENAI_API_KEY": "sk-deck-openai", "ANTHROPIC_API_KEY": "sk-deck-other",
        "BRAVE_API_KEY": "deck-brave", "CLAW_MODEL__MODEL": "deck-setting", "FD_SERVING_SANDBOX_PORTS": "8108",
        "FD_SERVING_ENV": "IMAGE_KEY", "IMAGE_KEY": "deck-image",
    }.items():
        monkeypatch.setenv(name, value)
    home = serving_deck.home_for(data, "helper", "k1")
    serving_deck.make_home(home)
    slug = await server.register_serving_process(key="k1", agent="helper", version="v1", user_id="srv-user",
                                                 manager_id="mgr", home=home)
    started: dict = {}

    class FakeProc:
        pid = 99_999_999   # no such process: nothing real is ever signalled

        def poll(self):
            return None

    def popen(argv, *, cwd, env, **_kw):
        started.update(argv=argv, cwd=cwd, env=env)
        return FakeProc()

    monkeypatch.setattr(server.subprocess, "Popen", popen)
    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "/opt/cc/bin/captain-claw-web")
    try:
        yield SimpleNamespace(db=db, slug=slug, home=home.resolve(), template=template.resolve(), data=data,
                              started=started, entry=lambda: dict(server._load_process_registry()[slug]))
    finally:
        await db.close()
        fd_auth._db = prev
        agent_secret.reset_cache_for_tests()


def _host(monkeypatch, info: dict) -> None:
    from captain_claw.flight_deck import external_tools

    monkeypatch.setattr(external_tools, "sandbox_info", lambda: dict(info))


async def test_a_users_process_starts_in_its_sandbox(deck, monkeypatch):
    from captain_claw.flight_deck import agent_secret, server

    _host(monkeypatch, READY_HOST)
    entry = deck.entry()
    assert server._start_registered_process(deck.slug, entry) is True
    got = _flags(deck.started["argv"])
    port = str(entry["web_port"])
    assert deck.started["argv"][:4] == [sys.executable, "-E", "-s", str(LAUNCHER)]
    assert got["switches"] == {"--strict", "--no-unix"}
    assert got["program"] == ["/opt/cc/bin/captain-claw-web", "--port", port]
    assert got["rw"] == [str(deck.home)]
    assert str(deck.template) in got["ro"]
    # The lessons its manager approves (P6): read only, made before it starts.
    lessons = (deck.template.parent / "lessons").resolve()
    assert lessons.is_dir() and str(lessons) in got["ro"] and str(lessons) not in got["rw"]
    held = deck.data.resolve()
    assert not any(Path(p) == held or Path(p) in held.parents for p in got["ro"])
    # The deck, the web and DNS, its template's models, and what the operator added. Nothing else.
    assert set(got["connect"]) == {"25999", "80", "443", "53", "11434", "8108"}
    assert got["bind"] == [port]
    assert deck.started["cwd"] == str(deck.home)

    env = deck.started["env"]
    assert env["TMPDIR"] == str(deck.home / ".tmp") and (deck.home / ".tmp").is_dir()
    assert env["FD_AGENT_SHARED_SECRET"] == agent_secret.get_or_create_agent_secret()
    assert env["FD_URL"] == "http://localhost:25999"
    assert env["OPENAI_API_KEY"] == "sk-deck-openai"          # its template's model
    assert env["BRAVE_API_KEY"] == "deck-brave" and env["IMAGE_KEY"] == "deck-image"
    for secret in ("GOOGLE_OAUTH_CLIENT_SECRET", "SMTP_PASSWORD", "TELEGRAM_BOT_TOKEN", "ANTHROPIC_API_KEY",
                   "CLAW_MODEL__MODEL", "CAPTAIN_CLAW_FD_HOME", "FD_DATA_DIR"):
        assert secret not in env
    assert not any(v in ("deck-google", "deck-smtp", "deck-bot", "sk-deck-other") for v in env.values())


async def test_a_users_process_reaches_the_decks_model_relay(deck, monkeypatch, tmp_path):
    """The relay's port is in its sandbox, and the relay holds its calls to its
    template's models (docs/agent-without-litellm-plan.md, R2)."""
    from captain_claw.flight_deck import llm_relay, server
    from captain_claw.model_relay import TOKEN_ENV, URL_ENV
    from captain_claw.model_relay.access import token_hash

    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    relay = llm_relay.Relay(tmp_path / "relay-state")
    relay._port = 43219
    monkeypatch.setattr(llm_relay, "_RELAY", relay)
    _host(monkeypatch, READY_HOST)
    entry = deck.entry()
    assert server._start_registered_process(deck.slug, entry) is True
    got = _flags(deck.started["argv"])
    assert set(got["connect"]) == {"25999", "80", "443", "53", "11434", "8108", "43219"}
    env = deck.started["env"]
    assert env[URL_ENV] == "http://127.0.0.1:43219" and env[TOKEN_ENV] == relay.token()
    assert entry[llm_relay.ENTRY_FLAG] is True
    assert entry["relay_endpoints"] == [["openai", ""], ["ollama", "http://127.0.0.1:11434"]]

    monkeypatch.setattr(server, "_load_process_registry", lambda: {deck.slug: entry})
    listed = server._relay_snapshot()["agents"][token_hash(entry["web_auth"])]
    assert listed["endpoints"] == entry["relay_endpoints"] and listed["slug"] == deck.slug


async def test_no_sandbox_no_process(deck, monkeypatch):
    from captain_claw.flight_deck import server

    for missing in ("files", "network", "unix_filter"):
        _host(monkeypatch, {**READY_HOST, missing: False})
        assert server._start_registered_process(deck.slug, deck.entry()) is False
        assert not deck.started


async def test_sandbox_off_runs_without_it_and_still_without_the_decks_secrets(deck, monkeypatch):
    from captain_claw.flight_deck import server

    _host(monkeypatch, {**READY_HOST, "files": False})
    monkeypatch.setenv("FD_SERVING_SANDBOX", "off")
    entry = deck.entry()
    assert server._start_registered_process(deck.slug, entry) is True
    assert deck.started["argv"] == ["/opt/cc/bin/captain-claw-web", "--port", str(entry["web_port"])]
    env = deck.started["env"]
    assert "GOOGLE_OAUTH_CLIENT_SECRET" not in env and "SMTP_PASSWORD" not in env
    assert env["OPENAI_API_KEY"] == "sk-deck-openai"


# ── Sealed sign-in tokens ────────────────────────────────────────────


@pytest.fixture
async def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from captain_claw.flight_deck import google_oauth_routes as gr
    from captain_claw.flight_deck.db import FlightDeckDB

    store = FlightDeckDB(tmp_path / "fd.db")
    await store.init()
    await _add_user(store, "owner", role="admin")
    await _add_user(store, "ana", created="2026-01-02T00:00:00Z")
    monkeypatch.setattr(gr, "_primary_owner_cache", {"id": None, "at": 0.0})
    try:
        yield store
    finally:
        await store.close()


def _google(access: str = "g-access", refresh: str = "g-refresh-secret"):
    from captain_claw.google_oauth import GoogleOAuthTokens

    return GoogleOAuthTokens(access_token=access, refresh_token=refresh, expires_at=time.time() + 3600)


def _microsoft(access: str = "m-access", refresh: str = "m-refresh-secret"):
    from captain_claw.microsoft_oauth import MicrosoftOAuthTokens

    return MicrosoftOAuthTokens(access_token=access, refresh_token=refresh, expires_at=time.time() + 3600)


@pytest.mark.parametrize("service", ["google", "microsoft"])
async def test_sign_in_tokens_are_sealed_at_rest(db, service):
    from captain_claw.flight_deck import google_oauth_routes as gr
    from captain_claw.flight_deck import microsoft_oauth_routes as mr

    mod, tokens = (gr, _google()) if service == "google" else (mr, _microsoft())
    await mod._store_tokens(db, "ana", tokens)
    raw = await db.get_setting("ana", mod._K_TOKENS)
    assert raw.startswith("fdk1:")
    assert tokens.refresh_token not in raw and tokens.access_token not in raw
    loaded = await mod._load_tokens(db, "ana")
    assert loaded.refresh_token == tokens.refresh_token and loaded.access_token == tokens.access_token


@pytest.mark.parametrize("service", ["google", "microsoft"])
async def test_tokens_stored_before_sealing_still_open_and_are_sealed_at_start(db, service):
    from captain_claw.flight_deck import google_oauth_routes as gr
    from captain_claw.flight_deck import microsoft_oauth_routes as mr

    mod, tokens = (gr, _google()) if service == "google" else (mr, _microsoft())
    plain = json.dumps(tokens.to_dict())
    await db.set_settings("ana", {mod._K_TOKENS: plain})
    expected = 1
    if service == "google":   # the deployment-wide row from before per-user storage: the primary owner's
        await db.set_system_setting(gr._K_TOKENS, json.dumps(_google(refresh="legacy-refresh").to_dict()))
        expected = 2
    assert (await mod._load_tokens(db, "ana")).refresh_token == tokens.refresh_token
    assert await mod.seal_plain_tokens(db) == expected
    assert (await db.get_setting("ana", mod._K_TOKENS)).startswith("fdk1:")
    assert (await mod._load_tokens(db, "ana")).refresh_token == tokens.refresh_token
    if service == "google":
        assert (await db.get_system_setting(gr._K_TOKENS)).startswith("fdk1:")
        assert (await gr._load_tokens(db, "owner")).refresh_token == "legacy-refresh"
    assert await mod.seal_plain_tokens(db) == 0     # nothing left to seal


@pytest.mark.parametrize("service", ["google", "microsoft"])
async def test_tokens_sealed_with_another_key_read_as_not_connected(db, service, tmp_path, monkeypatch):
    from captain_claw.flight_deck import fd_crypto
    from captain_claw.flight_deck import google_oauth_routes as gr
    from captain_claw.flight_deck import microsoft_oauth_routes as mr

    mod, tokens = (gr, _google()) if service == "google" else (mr, _microsoft())
    await mod._store_tokens(db, "ana", tokens)
    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "another_key"))
    fd_crypto.reset_for_tests()
    assert await mod._load_tokens(db, "ana") is None


def test_sealed_text():
    from captain_claw.flight_deck import fd_crypto

    sealed = fd_crypto.seal_text('{"refresh_token": "r"}')
    assert fd_crypto.is_sealed(sealed) and "refresh_token" not in sealed
    assert fd_crypto.open_text(sealed) == '{"refresh_token": "r"}'
    assert fd_crypto.open_text('{"plain": 1}') == '{"plain": 1}'
    assert fd_crypto.open_text("") == "" and fd_crypto.open_text(None) is None
    assert fd_crypto.open_text("fdk1:not-a-token") is None
    assert fd_crypto.open_text(fd_crypto.SEALED_PREFIX + fd_crypto.seal({"not": "text"})) is None


# ── On Linux: the sandbox, for real ──────────────────────────────────

PROBE = textwrap.dedent("""
    import json, os, socket, sys
    home, template, data, allowed, refused, own = sys.argv[1:7]
    out = {}

    def attempt(name, fn):
        try:
            fn()
            out[name] = "ok"
        except OSError as exc:
            out[name] = type(exc).__name__

    attempt("read_home", lambda: open(os.path.join(home, "mine.txt")).read())
    attempt("write_home", lambda: open(os.path.join(home, "new.txt"), "w").write("x"))
    attempt("read_template", lambda: open(os.path.join(template, "config.yaml")).read())
    attempt("write_template", lambda: open(os.path.join(template, "x.txt"), "w").write("x"))
    attempt("read_deck_data", lambda: open(os.path.join(data, "secret.txt")).read())
    attempt("list_above_home", lambda: os.listdir(os.path.dirname(data)))
    attempt("read_other_proc", lambda: open("/proc/1/environ", "rb").read())
    attempt("read_own_proc", lambda: open("/proc/self/status").read())
    attempt("unix_socket", lambda: socket.socket(socket.AF_UNIX).close())
    attempt("socketpair", lambda: [s.close() for s in socket.socketpair()])

    def connect(port):
        with socket.create_connection(("127.0.0.1", int(port)), timeout=5):
            pass

    def bind(port):
        with socket.socket() as s:
            s.bind(("127.0.0.1", int(port)))

    attempt("connect_allowed", lambda: connect(allowed))
    attempt("connect_refused", lambda: connect(refused))
    attempt("bind_own", lambda: bind(own))
    attempt("bind_other", lambda: bind(refused))
    print(json.dumps(out))
""")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not READY, reason="needs Linux with Landlock ABI 4+ on x86_64 or aarch64")
def test_on_linux_a_users_process_reaches_only_its_own(tmp_path):
    data = tmp_path / "fd-data"
    home = data / "homes" / "helper" / "abc"
    template = data / "templates" / "helper" / "v1"
    for folder in (home, template):
        folder.mkdir(parents=True)
    (home / "mine.txt").write_text("mine")
    (template / "config.yaml").write_text("model: {}\n")
    (data / "secret.txt").write_text("the deck's")
    listeners = []
    for _ in range(2):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        listeners.append(s)
    allowed, refused = (s.getsockname()[1] for s in listeners)
    own = _free_port()
    try:
        argv = serving_deck.sandbox_command(
            [sys.executable, "-I", "-c", PROBE, str(home), str(template), str(data), str(allowed), str(refused),
             str(own)], home=home, template=template, web_port=own, connect=[allowed], protected=[data])
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60, cwd=str(home),
                              env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    finally:
        for s in listeners:
            s.close()
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert got == {
        "read_home": "ok", "write_home": "ok", "read_template": "ok", "write_template": "PermissionError",
        "read_deck_data": "PermissionError", "list_above_home": "PermissionError",
        "read_other_proc": "PermissionError", "read_own_proc": "ok",
        "unix_socket": "PermissionError", "socketpair": "ok",
        "connect_allowed": "ok", "connect_refused": "PermissionError",
        "bind_own": "ok", "bind_other": "PermissionError",
    }, got
