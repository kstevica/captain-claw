"""Flight Deck's side of the model relay (flight_deck/llm_relay.py): the switch,
the relay's process (started, found again after a deck restart, replaced when
its code changed, stopped), what the agents it spawns are given, and the list
of who may call it that Flight Deck sends the relay (R2), Flight Deck among them
for its own calls (R4)."""

from __future__ import annotations

import asyncio
import json
import os

import httpx
import pytest

from captain_claw.flight_deck import llm_relay, proc_compat
from captain_claw.llm import model_calls, relay_client
from captain_claw.model_relay import TOKEN_ENV, URL_ENV
from captain_claw.model_relay.access import token_hash


@pytest.fixture(autouse=True)
def _no_relay_left():
    """A relay a test started leaves this process's own calls as they were."""
    yield
    relay_client.use(None)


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

    # What the Settings switch shows: who decides and which way, and why the
    # relay can't run here (the desktop app), none of it stored.
    assert out["llm_relay_env_on"] is None
    monkeypatch.setattr(llm_relay, "can_run_here", lambda: (False, "the desktop app can't run it yet"))
    view = await admin_routes.get_config(admin={})
    assert view["llm_relay_from_env"] is True and view["llm_relay_env_on"] is False
    assert view["llm_relay_unavailable"] == "the desktop app can't run it yet"
    monkeypatch.setattr(llm_relay, "can_run_here", lambda: (True, ""))
    assert (await admin_routes.get_config(admin={}))["llm_relay_unavailable"] == ""
    assert json.loads(db.stored) == {llm_relay.SETTING: True}


def test_a_serving_deck_runs_the_relay_too(monkeypatch):
    """Its users' sandboxes may reach the relay's port (R2)."""
    from captain_claw.flight_deck import serving_deck

    monkeypatch.setattr(serving_deck, "active", lambda: False)
    normal = llm_relay.can_run_here()
    monkeypatch.setattr(serving_deck, "active", lambda: True)
    assert llm_relay.can_run_here() == normal


# ── What agents get ──────────────────────────────────────────────────────


def test_an_agent_gets_the_relay_only_while_it_runs(monkeypatch, tmp_path):
    from captain_claw.flight_deck import server

    relay = llm_relay.Relay(tmp_path)
    monkeypatch.setattr(llm_relay, "_RELAY", relay)
    inherited = {URL_ENV: "http://elsewhere.test", TOKEN_ENV: "not-ours", "PATH": "/bin"}

    env = dict(inherited)
    assert server._pin_llm_relay(env, "web-token") is False
    assert env == {"PATH": "/bin"}  # nothing inherited survives

    relay._port = 43210
    env = dict(inherited)
    # The relay knows an agent by its web token: one without keeps its own LiteLLM.
    assert server._pin_llm_relay(env, "") is False and URL_ENV not in env
    assert server._pin_llm_relay(env, "web-token") is True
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


# ── Who may call (R2) ────────────────────────────────────────────────────


def test_the_list_flight_deck_sends_the_relay(monkeypatch):
    from captain_claw.flight_deck import agent_secret, server

    monkeypatch.setattr(agent_secret, "get_or_create_agent_secret", lambda: "deck-secret")
    served = {"serving": {"home": "/h"}, "template": "helper@v1", "owner": "u2"}
    registry = {
        "mine": {"web_auth": "tok-mine", "owner": "u1", "pid": 1},
        "user-a": {**served, "web_auth": "tok-a", llm_relay.ENTRY_FLAG: True,
                   "relay_endpoints": [["openai", "http://127.0.0.1:8080/v1"]]},
        "user-b": {**served, "web_auth": "tok-b"},  # started before the relay: nothing
        "old": {"owner": "u1", "pid": 2},  # no web token: the relay can't know it
    }
    monkeypatch.setattr(server, "_load_process_registry", lambda: registry)
    snap = server._relay_snapshot()
    assert snap["secret_sha256"] == token_hash("deck-secret")
    assert snap["agents"] == {
        token_hash("tok-mine"): {"slug": "mine", "owner": "u1", "endpoints": None},
        token_hash("tok-a"): {"slug": "user-a", "owner": "u2",
                              "endpoints": [["openai", "http://127.0.0.1:8080/v1"]]},
        token_hash("tok-b"): {"slug": "user-b", "owner": "u2", "endpoints": []},
    }
    assert "tok-mine" not in json.dumps(snap) and "deck-secret" not in json.dumps(snap)
    # Its version follows its content.
    assert llm_relay.snapshot_version(snap) == llm_relay.snapshot_version(dict(snap))
    registry["mine"]["owner"] = "u3"
    assert llm_relay.snapshot_version(server._relay_snapshot()) != llm_relay.snapshot_version(snap)


def test_a_templates_model_endpoints():
    from captain_claw.flight_deck import server

    model = {"provider": "chatgpt", "model": "m",
             "allowed": [{"provider": "anthropic", "model": "c"},
                         {"provider": "openai", "model": "local", "base_url": "http://localhost:8080/v1/"},
                         {"provider": "", "model": "x"}, "junk"]}
    assert server._model_endpoints(model, {}) == [("openai", ""), ("anthropic", ""),
                                                  ("openai", "http://127.0.0.1:8080/v1")]
    # A blank endpoint is the one the environment names for the provider.
    env = {"OPENAI_BASE_URL": "http://gateway.test/v1", "ANTHROPIC_BASE_URL": "https://api.anthropic.com"}
    assert server._model_endpoints(model, env) == [("openai", "http://gateway.test/v1"), ("anthropic", ""),
                                                   ("openai", "http://127.0.0.1:8080/v1")]


def test_a_restart_keeps_what_the_start_recorded():
    from captain_claw.flight_deck import server

    started = {"pid": 5, llm_relay.ENTRY_FLAG: True, "relay_endpoints": [["openai", ""]]}
    on_disk = {"pid": None, "web_port": 1}
    server._carry_relay_marks(started, on_disk)
    assert on_disk[llm_relay.ENTRY_FLAG] is True and on_disk["relay_endpoints"] == [["openai", ""]]
    server._carry_relay_marks({"pid": 6}, on_disk)  # started again without the relay
    assert llm_relay.ENTRY_FLAG not in on_disk and "relay_endpoints" not in on_disk


# ── The relay's process ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_start_find_again_replace_and_stop(quiet_home, monkeypatch):
    if not llm_relay.can_run_here()[0]:
        pytest.skip("the relay can't run here")
    monkeypatch.setenv(llm_relay.ENV_SWITCH, "1")
    data = quiet_home / "deck"

    agents = {token_hash("tok-mine"): {"slug": "mine", "owner": "u", "endpoints": None}}
    snapshot = lambda: {"secret_sha256": "", "agents": dict(agents)}  # noqa: E731
    first = llm_relay.Relay(data, snapshot=snapshot)
    await first.ensure()
    try:
        assert first.status()["running"], first.last_error
        pid, port = first._pid, first._port
        assert sorted(first.agent_env()) == sorted([URL_ENV, TOKEN_ENV])
        control = data / llm_relay.DIR_NAME / "relay.control"
        assert oct(control.stat().st_mode & 0o777) == "0o600"
        assert control.read_text().strip() not in json.dumps(first.agent_env())
        # It got the list as it started: the agent, and Flight Deck itself,
        # whose own calls go there now (under a token its children never see).
        health = await first._health(port)
        assert health["agents"] == 2 and health["snapshot"]
        assert relay_client.relay_url() == first.url() and URL_ENV not in os.environ
        assert first._caller not in json.dumps(first.agent_env())
        with pytest.raises(relay_client.RelayCallError) as reached:
            await model_calls.completion(model="openai/gpt-test", api_base="http://127.0.0.1:9/v1",
                                         api_key="k", timeout=5, messages=[{"role": "user", "content": "hi"}])
        assert not reached.value.relay, reached.value  # LiteLLM's own error: nothing listens there

        # Only a listed agent's calls reach LiteLLM, and the relay's log holds
        # none of a call's words.
        canary = "CANARY-relay-log-9b2c"
        call = {"messages": [{"role": "user", "content": canary}],
                "route": {"model": "openai/gpt-test", "api_base": "http://127.0.0.1:9/v1", "api_key": canary,
                          "timeout": 5}}
        headers = {"authorization": f"Bearer {first.token()}"}
        async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
            url = f"{first.url()}/v1/acompletion"
            refused = await client.post(url, json=call, headers={**headers, "x-agent-auth": "tok-other"})
            assert refused.status_code == 403 and refused.json()["error"]["type"] == "RelayUnknownAgent"
            tried = await client.post(url, json=call, headers={**headers, "x-agent-auth": "tok-mine"})
            assert tried.status_code not in (401, 403, 503), tried.text  # it reached LiteLLM (nothing listens)
            # A new agent is sent at once, not at the next watch.
            first.start_watching()
            agents[token_hash("tok-new")] = {"slug": "new", "owner": "u", "endpoints": None}
            first.agents_changed()
            for _ in range(50):
                await asyncio.sleep(0.1)
                if (await first._health(port))["agents"] == 3:
                    break
            assert (await first._health(port))["agents"] == 3
            assert (await client.post(url, json=call, headers={**headers, "x-agent-auth": "tok-new"})
                    ).status_code not in (401, 403, 503)
            # A relay that ends is started again on its port, though the
            # connections it closed still wait out TIME_WAIT there: the
            # agents already running have that address.
            assert (await client.get(f"{first.url()}/health", headers=headers)).status_code == 200
            if first._task is not None:
                first._task.cancel()
                first._task = None
            ended = first._pid
            proc_compat.terminate(ended)
            for _ in range(100):
                if proc_compat.reaped(ended) or not proc_compat.pid_alive(ended):
                    break
                await asyncio.sleep(0.1)
            await first.ensure()
            assert first.status()["running"] and first._pid != ended and first._port == port
            assert (await first._health(port))["agents"] == 3  # and it has the list again
            pid = first._pid
        log_text = (data / llm_relay.DIR_NAME / "relay.log").read_text(encoding="utf-8", errors="replace")
        assert "Relay call" in log_text and canary not in log_text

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
        assert not relay_client.enabled()  # Flight Deck's calls: its own LiteLLM again
        assert not (data / llm_relay.DIR_NAME / "relay.json").exists()

        # Off, but an agent started with it still runs: it stays.
        kept = llm_relay.Relay(data, in_use=lambda: True)
        await kept.ensure()
        assert kept.status()["running"]
        assert not relay_client.enabled()  # the switch is off: Flight Deck's calls stay its own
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
