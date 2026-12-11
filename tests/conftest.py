"""Shared test setup."""

import asyncio
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import pytest

# ── Tests never use the developer's own Captain ──────────────────────
# Everything under ~/.captain-claw (sessions.db, datastore.db, insights.db,
# config.yaml, the deck's data …) is found through HOME when it is used, so a
# test that ran an agent turn read and wrote the real files. HOME is a
# throwaway folder for the whole run, set before Captain is imported. Caches
# that live under the real HOME and are only read (Playwright's browsers,
# Hugging Face models) keep their real place. Tests that need a HOME of their
# own still set it with monkeypatch.
_REAL_HOME = Path.home()
for _var, _sub in (
    (
        "PLAYWRIGHT_BROWSERS_PATH",
        "Library/Caches/ms-playwright" if sys.platform == "darwin" else ".cache/ms-playwright",
    ),
    ("HF_HOME", ".cache/huggingface"),
):
    if not os.environ.get(_var) and (_REAL_HOME / _sub).is_dir():
        os.environ[_var] = str(_REAL_HOME / _sub)
_TEST_HOME = tempfile.mkdtemp(prefix="captain-claw-test-home-")
os.environ["HOME"] = _TEST_HOME

# The deck's data (server.DATA_DIR and everything placed beside it) is
# FD_DATA_DIR, else ./fd-data under the current directory: a run from a
# checkout that also runs a deck wrote into that deck's real data (its process
# registry, beings, task board, VFS …). A throwaway folder too, whatever the
# shell says; CAPTAIN_CLAW_FD_HOME would win over it, so it goes.
_TEST_FD_DATA = tempfile.mkdtemp(prefix="captain-claw-test-fd-data-")
os.environ["FD_DATA_DIR"] = _TEST_FD_DATA
os.environ.pop("CAPTAIN_CLAW_FD_HOME", None)
# The deck's memory guard restarts agents over a limit: in a test run the
# "agents" in a registry can be the test process itself. Off; its own tests set it.
os.environ["FD_AGENT_MEMORY_LIMIT_MB"] = "-1"

# The deck's server calls load_dotenv() when it is imported, and that walks up
# from the code to the first .env it finds: a checkout's own .env (or, for a
# worktree, the main checkout's) leaked its values into every later test.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"


# ── SQLite worker threads never hang the run ─────────────────────────
# aiosqlite runs each connection on a thread of its own. Module-wide managers
# (sessions, datastore, insights …) keep their connection from test to test,
# and every test runs on an event loop of its own. Two ways that hung:
import aiosqlite.core as _aiosqlite_core  # noqa: E402


# 1. The thread ends only when its connection is closed, and nothing closes
#    those managers: pytest printed its summary, then waited for the threads
#    forever. Here they are daemon threads, so the process ends with pytest.
class _DaemonThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("daemon", True)
        super().__init__(*args, **kwargs)


_aiosqlite_core.Thread = _DaemonThread


# 2. A query still running when its test's loop closed killed the thread:
#    handing the answer to a closed loop raises, and so does handing over that
#    error. The connection still looked open, so the next test that used the
#    manager waited forever (test_context_placement, about one run in three).
#    Here an answer nobody can receive is dropped and the thread goes on.
def _deliver(future, setter, value):
    if future is None:
        return
    try:
        future.get_loop().call_soon_threadsafe(setter, future, value)
    except RuntimeError:  # the loop that asked is closed: nobody waits for it
        pass


def _worker_that_outlives_closed_loops(tx):
    while True:
        future, function = tx.get()
        try:
            result = function()
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            _deliver(future, _aiosqlite_core.set_exception, e)
            continue
        _deliver(future, _aiosqlite_core.set_result, result)
        if result is _aiosqlite_core._STOP_RUNNING_SENTINEL:
            break


_aiosqlite_core._connection_worker_thread = _worker_that_outlives_closed_loops


def pytest_unconfigure(config):
    shutil.rmtree(_TEST_HOME, ignore_errors=True)
    shutil.rmtree(_TEST_FD_DATA, ignore_errors=True)


@pytest.fixture(autouse=True)
def _record_of_written_files_in_tmp(tmp_path, monkeypatch):
    """The write tool remembers the files the agent wrote in a small database
    next to the session DB (written_by_agent): every test gets its own, so no
    test writes into a real ~/.captain-claw."""
    from captain_claw import written_by_agent

    monkeypatch.setattr(written_by_agent, "DB_PATH_OVERRIDE", tmp_path / "written_by_agent.db")
    yield
    with written_by_agent._LOCK:
        for conn in written_by_agent._CONNS.values():
            conn.close()
        written_by_agent._CONNS.clear()


@pytest.fixture(autouse=True)
def _no_session_store_in_a_gone_tmp_path(tmp_path):
    """The process-wide session store is made by the first test that builds
    an agent, under that test's HOME. A passing test's tmp_path is deleted
    (tmp_path_retention_policy = "failed"), so a store made there failed
    every later test that saved a session. Such a store goes with its test."""
    yield
    from captain_claw import session

    manager = session._manager
    if manager is None or not Path(manager.db_path).is_relative_to(tmp_path):
        return
    session._manager = None
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(manager.close())
    except Exception:
        pass
    finally:
        loop.close()


@pytest.fixture(autouse=True)
def _deck_data_key_in_tmp(tmp_path, monkeypatch):
    """Flight Deck seals sign-in tokens with its data key (fd_crypto): every
    test gets a key of its own, so none reads or creates the real one. A test
    that names its own key file sets FD_DATA_KEY_FILE after this."""
    from captain_claw.flight_deck import fd_crypto

    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "data_key"))
    fd_crypto.reset_for_tests()
    yield
    fd_crypto.reset_for_tests()
