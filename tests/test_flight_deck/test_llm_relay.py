"""Flight Deck's side of the model relay (flight_deck/llm_relay.py): the switch,
the relay's process (started, found again after a deck restart, replaced when
its code changed, stopped), and what the agents it spawns are given."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from captain_claw.flight_deck import llm_relay, proc_compat
from captain_claw.model_relay import TOKEN_ENV, URL_ENV


@pytest.fixture
def quiet_home(tmp_path, monkeypatch):
    """The relay inherits HOME: a throwaway one."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return tmp_path


# ── The switch ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("raw,want", [("1", True), ("on", True), ("0", False), ("off", False),
                                      ("", None), ("maybe", None)])
def test_the_env_switch(raw, want, monkeypatch):
    monkeypatch.setenv(llm_relay.ENV_SWITCH, raw)
    assert llm_relay.env_switch() is want


@pytest.mark.asyncio
async def test_the_admin_setting_is_off_by_default_and_turns_it_on(monkeypatch):
    from captain_claw.flight_deck import admin_routes

    assert admin_routes.SYSTEM_CONFIG_DEFAULTS[llm_relay.SETTING] is False
    monkeypatch.delenv(llm_relay.ENV_SWITCH, raising=False)

    class _DB:
        stored = None

        async def get_system_setting(self, key):
            return self.stored

        async def set_system_setting(self, key, value):
            self.stored = value

    db = _DB()
    monkeypatch.setattr(admin_routes, "get_db", lambda: db)
    monkeypatch.setattr("captain_claw.flight_deck.auth.get_db", lambda: db)
    refreshed = []

    async def _refresh():
        refreshed.append(True)

    monkeypatch.setattr(llm_relay, "refresh", _refresh)
    assert await llm_relay.setting_on() is False

    out = await admin_routes.update_config(admin_routes.UpdateConfigRequest(llm_relay_enabled=True), admin={})
    assert out[llm_relay.SETTING] is True
    assert out["llm_relay_status"]["running"] is False and out["llm_relay_from_env"] is False
    assert json.loads(db.stored) == {llm_relay.SETTING: True}  # the view's fields aren't stored
    assert await llm_relay.setting_on() is True
    await asyncio.sleep(0)
    assert refreshed == [True]  # acted on now, not at the next watch

    monkeypatch.setenv(llm_relay.ENV_SWITCH, "0")  # the deck's operator decides
    assert await llm_relay.setting_on() is False


def test_no_relay_on_a_serving_deck(monkeypatch):
    from captain_claw.flight_deck import serving_deck

    monkeypatch.setattr(serving_deck, "active", lambda: True)
    ok, why = llm_relay.can_run_here()
    assert not ok and "serving deck" in why


# ── What agents get ──────────────────────────────────────────────────────


def test_an_agent_gets_the_relay_only_while_it_runs(monkeypatch, tmp_path):
    from captain_claw.flight_deck import server

    relay = llm_relay.Relay(tmp_path)
    monkeypatch.setattr(llm_relay, "_RELAY", relay)
    inherited = {URL_ENV: "http://elsewhere.test", TOKEN_ENV: "not-ours", "PATH": "/bin"}

    env = dict(inherited)
    assert server._pin_llm_relay(env) is False
    assert env == {"PATH": "/bin"}  # nothing inherited survives

    relay._port = 43210
    env = dict(inherited)
    assert server._pin_llm_relay(env) is True
    assert env[URL_ENV] == "http://127.0.0.1:43210"
    assert env[TOKEN_ENV] == relay.token() and len(env[TOKEN_ENV]) >= 32
    assert oct((tmp_path / llm_relay.DIR_NAME / "relay.secret").stat().st_mode & 0o777) == "0o600"


def test_the_relay_stays_while_an_agent_started_with_it_runs(monkeypatch):
    from captain_claw.flight_deck import server

    me = os.getpid()
    registry = {"a": {"pid": me}, "b": {"pid": 999_999_999, llm_relay.ENTRY_FLAG: True}}
    monkeypatch.setattr(server, "_load_process_registry", lambda: registry)
    assert server._relay_in_use() is False
    registry["a"][llm_relay.ENTRY_FLAG] = True
    assert server._relay_in_use() is True


def test_the_relays_environment_has_no_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-for-the-relay")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-for-the-relay")
    monkeypatch.setenv("FD_AGENT_SHARED_SECRET", "not-for-the-relay")
    env = llm_relay.Relay(tmp_path)._env()
    assert not any(v == "sk-test-not-for-the-relay" or v == "not-for-the-relay" for v in env.values())
    assert env[TOKEN_ENV] and env["PATH"] == os.environ["PATH"]


# ── The relay's process ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_start_find_again_replace_and_stop(quiet_home, monkeypatch):
    if not llm_relay.can_run_here()[0]:
        pytest.skip("the relay can't run here")
    monkeypatch.setenv(llm_relay.ENV_SWITCH, "1")
    data = quiet_home / "deck"

    first = llm_relay.Relay(data)
    await first.ensure()
    try:
        assert first.status()["running"], first.last_error
        pid, port = first._pid, first._port
        assert sorted(first.agent_env()) == sorted([URL_ENV, TOKEN_ENV])

        # A restarted Flight Deck finds the relay it left running.
        again = llm_relay.Relay(data)
        await again.ensure()
        assert (again._pid, again._port) == (pid, port)

        # One from older code is replaced, on the same port with the same token.
        newer = llm_relay.Relay(data)
        newer._code = "newer-code"
        await newer.ensure()
        assert newer._pid != pid and newer._port == port
        assert newer.token() == first.token()
        assert not proc_compat.pid_alive(pid)

        # Off, and no agent uses it: it stops.
        monkeypatch.setenv(llm_relay.ENV_SWITCH, "0")
        replaced = newer._pid
        await newer.ensure()
        assert not newer.status()["running"] and not proc_compat.pid_alive(replaced)
        assert not (data / llm_relay.DIR_NAME / "relay.json").exists()

        # Off, but an agent started with it still runs: it stays.
        kept = llm_relay.Relay(data, in_use=lambda: True)
        await kept.ensure()
        assert kept.status()["running"]
        await kept.stop()
        assert not kept.status()["running"]
    finally:
        if first._pid and proc_compat.pid_alive(first._pid):
            proc_compat.kill(first._pid)
        info = data / llm_relay.DIR_NAME / "relay.json"
        if info.exists():
            left = json.loads(info.read_text()).get("pid")
            if left and proc_compat.pid_alive(left):
                proc_compat.kill(left)
