"""A run's own safety ceiling, and a First Mate factory's.

A run with no token cap stops at Bat's safety ceiling (and each of its steps may use
a third of it). The deck sets it (``CLAW_BAT_TOKEN_CEILING``); a run or a factory may
now set its own. Pinned here:

* a run's own ceiling (``config.token_ceiling``) replaces the deck's: tokens, or -1
  for none; 0 or missing takes the deck's. Its steps' share follows it, and the stop
  says whose ceiling it was;
* a start from the Bat page or an agent takes it, checked: 1M to 1B tokens, -1 or 0;
* a factory's safety stop reaches its runs, a going run follows a change at once
  (also through the page), Continue takes it up, and an improvement run keeps its own.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException

import captain_claw.flight_deck.bat_loop as _bl
from captain_claw.flight_deck import bat_routes
from captain_claw.flight_deck import first_mate_routes as routes
from captain_claw.flight_deck import first_mate_runs as runs
from captain_claw.flight_deck import first_mate_store as fm
from captain_claw.flight_deck.bat_loop import BatDriver
from captain_claw.flight_deck.bat_store import BatStore

BOB = "user-bob"
ME = {"id": BOB, "role": "user"}


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    from captain_claw.flight_deck import tool_audit_routes
    monkeypatch.setattr(tool_audit_routes, "_data_dir", None)
    monkeypatch.setattr(tool_audit_routes, "_store", None)
    monkeypatch.delenv("CLAW_BAT_TOKEN_CEILING", raising=False)


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = fm.FirstMateStore(tmp_path / "first_mate.db")
    monkeypatch.setattr(fm, "_STORE", s)
    s.set_settings({"enabled": True, "admins_only": False})
    return s


@pytest.fixture
async def bat(tmp_path, monkeypatch):
    b = BatStore(tmp_path / "bat.db")
    await b.init()

    async def kick():
        return 0

    monkeypatch.setattr(_bl, "_STORE", b)
    monkeypatch.setattr(_bl, "kick", kick)
    monkeypatch.setattr(_bl, "_STOP_CHILDREN", None)
    yield b
    await b.close()


def _live(store):
    f = store.create(BOB, title="Lead list", charter="Collect public leads with a reason they fit.")
    return store.approve(f["id"], 1, f["draft"]["sha"], BOB)


async def _cfg(bat, bid):
    return (await bat.get_run(bid))["config"]


# ── a run's own ceiling ────────────────────────────────────────────────

def test_a_runs_own_ceiling_replaces_the_decks(monkeypatch):
    monkeypatch.setenv("CLAW_BAT_TOKEN_CEILING", "21000000")
    deck = {"config": {}}
    own = {"config": {"token_ceiling": 60_000_000, "cap_base": 5_000_000}}
    never = {"config": {"token_ceiling": -1}}
    assert (_bl.own_ceiling(deck), _bl.run_ceiling(deck), _bl.ceiling_for(deck)) == (0, 21_000_000, 21_000_000)
    assert (_bl.run_ceiling(own), _bl.ceiling_for(own)) == (60_000_000, 65_000_000)  # counted from where it went on
    assert (_bl.own_ceiling(never), _bl.run_ceiling(never), _bl.ceiling_for(never)) == (-1, 0, 0)
    # its steps' share follows it: a third, and none with no ceiling
    assert _bl.step_token_limit(deck) == 7_000_000
    assert _bl.step_token_limit(own) == 20_000_000
    assert _bl.step_token_limit(never) == 0
    # a cap of its own still wins over any ceiling; a set step share too
    assert _bl.ceiling_for({"config": {"token_ceiling": 60_000_000, "token_cap": 3_000_000}}) == 0
    assert _bl.step_token_limit({"config": {"token_ceiling": 60_000_000, "step_token_limit": 1234}}) == 1234


def test_what_a_run_may_ask_for():
    assert [_bl.clean_ceiling(v) for v in (None, "", 0, -1, 1_000_000, 1_000_000_000, "60000000")] \
        == [0, 0, 0, -1, 1_000_000, 1_000_000_000, 60_000_000]
    for bad in (999_999, 1_000_000_001, -2, True, "lots"):
        with pytest.raises(ValueError):
            _bl.clean_ceiling(bad)


async def test_a_run_stops_at_its_own_ceiling_and_says_so(bat, monkeypatch):
    # Bat's own handlers, not the deck's (importing bat_routes registers those)
    monkeypatch.setattr(_bl, "_PLANNER", _bl._default_planner)
    monkeypatch.setattr(_bl, "_JUDGE", _bl._default_judge)
    for name in ("_ON_FINISH", "_GATE_CHECK", "_REPLANNER", "_POLL_SPEND", "_STEP_CHECK", "_CAP_REFRESH"):
        monkeypatch.setattr(_bl, name, None)
    monkeypatch.setattr(_bl, "_WATCH_INTERVAL_S", 0.05)

    async def one_big_step(run, step):
        return {"ok": True, "output": step["step_key"], "tokens": 600}

    async def make(**config):
        rid = f"bat_{uuid.uuid4().hex[:10]}"
        await bat.create_run(run_id=rid, owner_id="u1", title="t", task="do it",
                             config={"steps": ["a", "b"], **config}, llm_usd_cap=0.0, status="planning")
        return rid

    own = await make(token_ceiling=500)  # the deck's (20M) would let it finish
    assert await BatDriver(bat, attempt_runner=one_big_step).drive(own) == "error"
    assert (await bat.get_run(own))["stopped_reason"] == "llm_token_cap_reached"
    notes = [e["message"] for e in await bat.list_events(own) if e["stage"] == "note"]
    assert any("stopped at its own safety ceiling of 500 tokens" in n for n in notes)
    # none at all: it goes past the deck's
    monkeypatch.setenv("CLAW_BAT_TOKEN_CEILING", "500")
    assert await BatDriver(bat, attempt_runner=one_big_step).drive(await make(token_ceiling=-1)) == "done"


async def test_a_start_takes_the_ceiling_checked(bat):
    from captain_claw.flight_deck.bat_routes import _UiStartReq, ui_start
    got = await ui_start(_UiStartReq(task="Build it", token_ceiling=60_000_000), user={"id": BOB})
    run = await bat.get_run(got["run_id"])
    assert run["config"]["token_ceiling"] == 60_000_000
    summary = bat_routes._run_summary(run)
    assert (summary["token_ceiling"], summary["stops_at_tokens"], summary["cumulative_tokens"]) \
        == (60_000_000, 60_000_000, 0)
    plain = await bat.get_run((await ui_start(_UiStartReq(task="Build it"), user={"id": BOB}))["run_id"])
    assert "token_ceiling" not in plain["config"]
    assert bat_routes._run_summary(plain)["stops_at_tokens"] == _bl.TOKEN_CEILING  # the deck's
    with pytest.raises(HTTPException) as e:
        await ui_start(_UiStartReq(task="Build it", token_ceiling=5_000), user={"id": BOB})
    assert e.value.status_code == 400 and "token_ceiling" in e.value.detail


# ── a factory's safety stop ────────────────────────────────────────────

def test_the_factory_takes_the_range_bat_takes(store):
    assert fm.CEILING_RANGE == _bl.CEILING_RANGE
    f = _live(store)
    assert store.update_factory(f["id"], "owner", run_ceiling=60_000_000)["run_ceiling"] == 60_000_000
    assert store.update_factory(f["id"], "owner", run_ceiling=fm.UNLIMITED)["run_ceiling"] == fm.UNLIMITED
    assert store.update_factory(f["id"], "owner", run_ceiling=0)["run_ceiling"] == 0
    with pytest.raises(fm.FirstMateError):
        store.update_factory(f["id"], "owner", run_ceiling=500_000)


async def test_a_factorys_runs_take_its_safety_stop(store, bat):
    f = _live(store)
    store.update_factory(f["id"], "owner", run_tokens=fm.UNLIMITED, run_ceiling=60_000_000)
    run = await runs.start(f["id"], BOB, watch=False)
    bid = run["child_id"]
    cfg = await _cfg(bat, bid)
    assert (cfg["token_cap"], cfg["token_ceiling"]) == (0, 60_000_000)
    assert _bl.ceiling_for(await bat.get_run(bid)) == 60_000_000
    # changed on the page: the going run follows at once
    await routes.patch_factory(f["id"], {"run_ceiling": fm.UNLIMITED}, user=ME)
    assert (await _cfg(bat, bid))["token_ceiling"] == -1
    await routes.patch_factory(f["id"], {"run_ceiling": 0}, user=ME)  # back to the deck's
    assert "token_ceiling" not in await _cfg(bat, bid)
    assert await runs.sync_ceiling(await bat.get_run(bid)) is False  # nothing changed
    notes = [e["message"] for e in await bat.list_events(bid) if e["stage"] == "note"]
    assert any("safety ceiling changed: no ceiling now" in n for n in notes)
    # the page shows the deck's ceiling beside it
    detail = await routes.get_factory(f["id"], user=ME)
    assert detail["run_ceiling"] == 0 and detail["safety_stop"]["deck"] == _bl.TOKEN_CEILING
    # an improvement run keeps its own budget
    swarm = {"id": "bat_s", "config": {"factory_id": f["id"], "source": "captain_swarm", "token_ceiling": 5}}
    assert await runs.sync_ceiling(swarm) is False


async def test_continue_takes_up_the_factorys_safety_stop(store, bat):
    f = _live(store)
    store.update_factory(f["id"], "owner", run_tokens=fm.UNLIMITED)
    run = await runs.start(f["id"], BOB, watch=False)
    bid = run["child_id"]
    assert "token_ceiling" not in await _cfg(bat, bid)
    await bat.upsert_step(bid, "step-1", title="Collect", status="pending", seq=0)
    await bat.bump_cost(bid, 0.0, 20_000_100)
    await bat.set_status(bid, "error", stopped_reason="llm_token_cap_reached")
    await runs.refresh(run["id"])
    # changed while it was stopped, straight in the store (no going run to follow it)
    store.update_factory(f["id"], "owner", run_ceiling=50_000_000)
    await runs.continue_run(run["id"], BOB)
    b = await bat.get_run(bid)
    assert b["config"]["token_ceiling"] == 50_000_000
    assert _bl.ceiling_for(b) == 20_000_100 + 50_000_000  # counted from where it went on
