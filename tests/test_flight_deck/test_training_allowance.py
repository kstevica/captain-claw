"""The training allowance — ``usage_quota.training``: what teaching an agent
(its exams and practice, reading the documents it works from, drafting
lessons) may spend a day, apart from the person's own day's tokens; who it
holds, how its tokens get there (Flight Deck's own calls and the agent's exam
turns), and the places that wait for tomorrow when it's spent."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from captain_claw.flight_deck import rate_limiter, usage_quota
from captain_claw.flight_deck.auth import get_current_user, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB

LOOPBACK = ("127.0.0.1", 40001)


@pytest.fixture(autouse=True)
def _auth_on(monkeypatch):
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setattr(usage_quota, "STANDALONE_MODE", False)
    monkeypatch.setenv("FD_USAGE_FINISH_MINUTES", "0")
    # Which agents are being trained: each test starts with none.
    monkeypatch.setattr(usage_quota, "_TRAINING_RUNS", {})
    monkeypatch.setattr(usage_quota, "_TRAINING_UNTIL", {})


@pytest.fixture
async def fd_db(tmp_path: Path):
    from captain_claw.flight_deck import auth as fd_auth
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    try:
        yield db
    finally:
        await db.close()
        fd_auth._db = prev


async def _user(db, *, role="user", **meta) -> dict:
    return await db.create_user(f"{role}-{uuid.uuid4().hex[:8]}@example.com", "x", role=role, metadata=meta)


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK), base_url="http://fd.test")


def _app(user: dict | None = None) -> FastAPI:
    app = FastAPI()
    app.include_router(usage_quota.router)
    if user is not None:
        app.dependency_overrides[get_current_user] = lambda: user
    return app


def _spend(day: str, *, fresh: int) -> dict:
    return {"day": day, "model": "deepseek-flash", "byok": 0, "input_tokens": fresh, "output_tokens": 0,
            "cache_write_tokens": 0, "cache_read_tokens": 0, "calls": 3}


# ── Plans ────────────────────────────────────────────────────────────


def test_every_plan_has_a_training_allowance():
    plans = rate_limiter.DEFAULT_PLAN_LIMITS
    assert plans["free"]["training_tokens_per_day"] == 2_000_000
    assert plans["premium"]["training_tokens_per_day"] == 10_000_000
    assert plans["enterprise"]["training_tokens_per_day"] == 0          # unlimited
    assert "training_tokens_per_day" in rate_limiter.PLAN_FIELDS       # a person's own number overrides it


def test_an_admin_sets_it_per_plan_and_per_person():
    from captain_claw.flight_deck import admin_routes

    assert admin_routes.UpdatePlanRequest(training_tokens_per_day=5).training_tokens_per_day == 5
    with pytest.raises(ValidationError):
        admin_routes.UpdatePlanRequest(training_tokens_per_day=-1)
    assert admin_routes.UpdateUserRequest(training_tokens_per_day=7).training_tokens_per_day == 7
    person = {"metadata": json.dumps({"plan": "free", "training_tokens_per_day": 123})}
    assert rate_limiter.get_user_limits(person)["training_tokens_per_day"] == 123


# ── Its table ────────────────────────────────────────────────────────


async def test_training_usage_adds_up_per_person_and_day(fd_db):
    day, before = "2026-12-08", "2026-12-07"
    await fd_db.add_training_usage("u1", day, tokens=100)
    assert await fd_db.add_training_usage("u1", day, tokens=50, byok_tokens=7) == {"tokens": 150, "byok_tokens": 7}
    await fd_db.add_training_usage("u1", before, tokens=-5)               # never takes away
    assert await fd_db.get_training_usage("u1", before) == {"tokens": 0, "byok_tokens": 0}
    assert await fd_db.get_training_usage("u2", day) == {"tokens": 0, "byok_tokens": 0}
    await fd_db.add_training_usage("u2", day, tokens=1)
    assert await fd_db.list_training_usage(day) == {"u1": {"tokens": 150, "byok_tokens": 7},
                                                    "u2": {"tokens": 1, "byok_tokens": 0}}
    assert await fd_db.list_training_usage("2026-01-01") == {}


# ── Training work ────────────────────────────────────────────────────


def test_training_marks_the_work_and_its_agent_for_a_while(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(usage_quota.time, "monotonic", lambda: clock[0])
    assert not usage_quota.in_training() and not usage_quota.agent_training("helpdesk")
    with usage_quota.training("helpdesk"):
        assert usage_quota.in_training() and usage_quota.agent_training("helpdesk")
        assert not usage_quota.agent_training("sales") and not usage_quota.agent_training("")
        with usage_quota.training("helpdesk"):     # two of its jobs at once
            pass
        clock[0] += 3600
        assert usage_quota.agent_training("helpdesk")            # the other one still runs
    assert not usage_quota.in_training()
    # A report from its last exam turn may come a moment late: it still counts.
    clock[0] += usage_quota.TRAINING_GRACE_S
    assert usage_quota.agent_training("helpdesk")
    clock[0] += 1
    assert not usage_quota.agent_training("helpdesk")
    with usage_quota.training():                                 # no agent named: the work only
        assert usage_quota.in_training() and not usage_quota.agent_training("")


async def test_a_job_runs_inside_training():
    async def job() -> tuple[bool, bool]:
        await asyncio.sleep(0)
        return usage_quota.in_training(), usage_quota.agent_training("helpdesk")

    task = asyncio.get_running_loop().create_task(usage_quota.as_training("helpdesk", job()))
    assert not usage_quota.in_training()                          # its caller isn't
    assert await task == (True, True)


async def test_tokens_spent_training_go_on_its_allowance(fd_db):
    u = await _user(fd_db)
    day = usage_quota.today()
    await usage_quota.record_tokens(fd_db, u["id"], 100)
    with usage_quota.training("helpdesk"):
        await usage_quota.record_tokens(fd_db, u["id"], 40)
        await usage_quota.record_tokens(fd_db, u["id"], 5, byok=True)          # on their own keys: apart
        await usage_quota.record_tokens(fd_db, u["id"], 3, training=False)     # said otherwise
        await usage_quota.record_tokens(fd_db, u["id"], 10**9)                 # one report stays capped
    await usage_quota.record_tokens(fd_db, u["id"], 7, training=True)
    cap = usage_quota._MAX_TOKENS_PER_REPORT
    assert await fd_db.get_training_usage(u["id"], day) == {"tokens": 47 + cap, "byok_tokens": 5}
    daily = await fd_db.get_daily_usage(u["id"], day)
    assert daily["tokens"] == 103 and daily["byok_tokens"] == 0


# ── Who it holds ─────────────────────────────────────────────────────


async def test_the_allowance_holds_until_its_limit(fd_db):
    u = await _user(fd_db, training_tokens_per_day=1_000)
    day = usage_quota.today()
    st = await usage_quota.training_status(fd_db, u["id"])
    assert st["tokens"] == {"used": 0, "limit": 1_000, "remaining": 1_000}
    assert not st["blocked"] and not st["exempt"] and not st["byok"] and st["day"] == day
    assert await usage_quota.training_blocked(u["id"]) is None
    await fd_db.add_training_usage(u["id"], day, tokens=999)
    assert not (await usage_quota.training_status(fd_db, u["id"]))["blocked"]
    await fd_db.add_training_usage(u["id"], day, tokens=1, byok_tokens=4)
    st = await usage_quota.training_blocked(u["id"])
    assert st is not None and st["blocked"] and st["tokens"]["remaining"] == 0 and st["byok_tokens"] == 4
    # Their own day isn't touched.
    assert (await usage_quota.status(fd_db, u["id"]))["blocked"] is None
    # A plan's own number, and 0 for none.
    premium = await _user(fd_db, plan="premium")
    limit = rate_limiter.PLAN_LIMITS["premium"]["training_tokens_per_day"]
    assert (await usage_quota.training_status(fd_db, premium["id"]))["tokens"]["limit"] == limit
    unlimited = await _user(fd_db, training_tokens_per_day=0)
    await fd_db.add_training_usage(unlimited["id"], day, tokens=10**9)
    st = await usage_quota.training_status(fd_db, unlimited["id"])
    assert not st["blocked"] and st["tokens"]["remaining"] is None


async def test_a_spent_day_doesnt_stop_training_nor_the_other_way(fd_db):
    u = await _user(fd_db, tokens_per_day=100, training_tokens_per_day=100)
    await usage_quota.record_tokens(fd_db, u["id"], 100)
    assert await usage_quota.automation_blocked(u["id"]) is not None
    assert await usage_quota.training_blocked(u["id"]) is None
    v = await _user(fd_db, tokens_per_day=100, training_tokens_per_day=100)
    await usage_quota.record_tokens(fd_db, v["id"], 100, training=True)
    assert await usage_quota.training_blocked(v["id"]) is not None
    assert await usage_quota.automation_blocked(v["id"]) is None


async def test_admins_and_own_keys_are_not_held(fd_db, monkeypatch):
    from captain_claw.flight_deck import byok

    day = usage_quota.today()
    admin = await _user(fd_db, role="admin", training_tokens_per_day=1)
    await fd_db.add_training_usage(admin["id"], day, tokens=5)
    st = await usage_quota.training_status(fd_db, admin["id"])
    assert st["exempt"] and not st["blocked"] and st["tokens"]["used"] == 5   # counted, never stopped
    u = await _user(fd_db, training_tokens_per_day=1)
    await fd_db.add_training_usage(u["id"], day, tokens=5)
    assert await usage_quota.training_blocked(u["id"]) is not None
    own = {u["id"]}

    async def allowed(_db):
        return True

    async def active(_db, uid):
        return uid in own
    monkeypatch.setattr(byok, "allowed", allowed)
    monkeypatch.setattr(byok, "active", active)
    st = await usage_quota.training_status(fd_db, u["id"])
    assert st["byok"] and not st["blocked"]
    assert await usage_quota.training_blocked(u["id"]) is None

    async def not_allowed(_db):
        return False
    monkeypatch.setattr(byok, "allowed", not_allowed)     # the deck doesn't take people's keys
    assert (await usage_quota.training_status(fd_db, u["id"]))["blocked"]


async def test_a_broken_check_lets_training_go(monkeypatch):
    async def broken(*_a, **_k):
        raise RuntimeError("db gone")
    monkeypatch.setattr(usage_quota, "training_status", broken)
    assert await usage_quota.training_blocked("u1") is None


# ── The day's meter leaves training out ──────────────────────────────


async def test_the_ledger_floor_leaves_training_out(fd_db):
    u = await _user(fd_db, messages_per_day=0, tokens_per_day=100_000)
    day = usage_quota.today()
    await fd_db.add_usage_spend("a", u["id"], [_spend(day, fresh=150_000)], 5)
    assert (await usage_quota.status(fd_db, u["id"]))["blocked"] == "tokens"
    # An exam's turns are in the agent's records too: the training allowance's.
    await fd_db.add_training_usage(u["id"], day, tokens=120_000)
    st = await usage_quota.status(fd_db, u["id"])
    assert st["tokens"]["used"] == 30_000 and st["blocked"] is None


async def test_their_quota_and_the_admins_day_show_it(fd_db):
    u = await _user(fd_db, training_tokens_per_day=500)
    admin = await _user(fd_db, role="admin")
    day = usage_quota.today()
    await fd_db.add_training_usage(u["id"], day, tokens=200)
    await fd_db.add_usage_spend("a", u["id"], [_spend(day, fresh=1_000)], 2)
    async with _client(_app(u)) as c:
        body = (await c.get("/fd/quota")).json()
    assert body["training"]["tokens"] == {"used": 200, "limit": 500, "remaining": 300}
    assert body["tokens"]["used"] == 800                                   # their own: the rest
    async with _client(_app(admin)) as c:
        usage = (await c.get("/fd/admin/usage/today")).json()["usage"]
    assert usage[u["id"]]["training"] == {"tokens": 200, "byok_tokens": 0}
    assert usage[u["id"]]["tokens"] == 800
    # A public page's visitor has no training to show.
    guest = await _user(fd_db, public={"ref": "process:helpdesk", "owner": u["id"], "code": "c1"})
    async with _client(_app(guest)) as c:
        assert "training" not in (await c.get("/fd/quota")).json()


# ── The agent's own exam turns ───────────────────────────────────────


async def test_an_exam_turns_report_counts_as_training_only_while_it_trains(fd_db, monkeypatch):
    from captain_claw.flight_deck import deep_memory_routes, server, speaker_grants

    owner = await _user(fd_db)
    member = await _user(fd_db)
    acting: list = [None]

    async def fake_acting(_request, **_k):
        return acting[0]
    monkeypatch.setattr(speaker_grants, "acting_member", fake_acting)
    monkeypatch.setattr(deep_memory_routes, "_agent_owner", lambda _r: owner["id"])
    agents = {"tok-helpdesk": "helpdesk", "tok-sales": "sales"}
    monkeypatch.setattr(server, "_find_agent_by_auth",
                        lambda tok: (tok in agents, owner["id"], agents.get(tok, "")))
    monkeypatch.setattr(server, "_load_process_registry", lambda: {})
    helpdesk, sales = {"X-Agent-Auth": "tok-helpdesk"}, {"X-Agent-Auth": "tok-sales"}

    async def report(tokens: int, headers: dict, training: bool = True) -> None:
        r = await c.post("/fd/quota/agent/usage", json={"tokens": tokens, "training": training}, headers=headers)
        assert r.status_code == 200, r.text

    day = usage_quota.today()
    async with _client(_app()) as c:
        await report(1, helpdesk)                       # nothing is training it: its own day
        with usage_quota.training("helpdesk"):
            await report(20, helpdesk)                  # its exam turn
            await report(300, helpdesk, training=False)  # its other work
            await report(4_000, sales)                  # another agent says so: not trained now
            await report(50_000, {})                    # an agent it can't tell
            acting[0] = speaker_grants.ActingMember(
                user_id=member["id"], owner=owner["id"], agent_ref="process:helpdesk", lane="A",
                turn="t", slug="helpdesk", name="Helpdesk")
            await report(600_000, helpdesk)             # a member's turn: theirs, never training
            acting[0] = None
    assert (await fd_db.get_training_usage(owner["id"], day))["tokens"] == 20
    assert (await fd_db.get_daily_usage(owner["id"], day))["tokens"] == 1 + 300 + 4_000 + 50_000
    assert (await fd_db.get_daily_usage(member["id"], day))["tokens"] == 600_000
    assert (await fd_db.get_training_usage(member["id"], day))["tokens"] == 0


async def test_a_visitors_turn_is_never_training(fd_db, monkeypatch):
    from captain_claw.flight_deck import deep_memory_routes, server, speaker_grants

    owner = await _user(fd_db)
    guest = await _user(fd_db, public={"ref": "process:helpdesk", "owner": owner["id"], "code": "c1"})

    async def nobody(_request, **_k):
        return None
    monkeypatch.setattr(speaker_grants, "acting_member", nobody)
    monkeypatch.setattr(deep_memory_routes, "_agent_owner", lambda _r: guest["id"])
    monkeypatch.setattr(server, "_find_agent_by_auth", lambda tok: (True, owner["id"], "helpdesk"))
    monkeypatch.setattr(server, "_load_process_registry", lambda: {})
    day = usage_quota.today()
    with usage_quota.training("helpdesk"):
        async with _client(_app()) as c:
            r = await c.post("/fd/quota/agent/usage", json={"tokens": 70, "training": True},
                             headers={"X-Agent-Auth": "tok"})
    assert r.status_code == 200
    assert (await fd_db.get_training_usage(guest["id"], day))["tokens"] == 0
    assert (await fd_db.get_daily_usage(guest["id"], day))["tokens"] == 70
    assert (await fd_db.get_visitor_usage(owner["id"], day))["tokens"] == 70   # the owner's visitor pot


async def test_the_agent_says_which_tokens_an_exam_turn_spent(monkeypatch):
    from captain_claw import fd_usage_report as rep

    sent: list = []

    class FakeClient:
        async def post(self, path, *, json=None, headers=None, params=None):
            sent.append(json)
            return httpx.Response(403 if headers else 200)
    monkeypatch.setattr(rep, "_client", lambda: FakeClient())
    monkeypatch.setenv("FD_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("FD_AGENT_SLUG", "helpdesk")
    monkeypatch.setenv("FD_OWNER_ID", "u1")
    rep.report_tokens(10)
    token = rep.bind_training()
    try:
        rep.report_tokens(20)
    finally:
        rep.reset_training(token)
    rep.report_tokens(30)
    for _ in range(3):
        await asyncio.sleep(0)
    assert sent == [{"tokens": 10}, {"tokens": 20, "training": True}, {"tokens": 30}]
    # A member's grant that closed: the report goes again, still as training.
    sent.clear()
    await rep._post(5, {"X-FD-Speaker-Grant": "g"}, {"fd_member": "1"}, True)
    assert sent == [{"tokens": 5, "training": True}] * 2


# ── What waits for tomorrow, and what runs as training ───────────────


async def test_a_spent_training_allowance_holds_exams_practice_reading_and_drafts(monkeypatch):
    from captain_claw.flight_deck import agent_exam as ex
    from captain_claw.flight_deck import agent_onboarding as ob
    from captain_claw.flight_deck import agent_practice as pr
    from captain_claw.flight_deck import agent_preset as ap

    async def spent(_uid, *_a, **_k):
        return True

    async def not_the_day(_uid):
        raise AssertionError("training asks its own allowance, not the day's")
    monkeypatch.setattr(ap, "_training_spent", spent)
    monkeypatch.setattr(ap, "_quota_spent", not_the_day)
    here = ("u1", {"name": "Helpdesk"}, Path("/nowhere"))
    monkeypatch.setattr(ex, "_place", lambda slug, user: here)
    monkeypatch.setattr(pr, "_place", lambda slug, user: here)
    monkeypatch.setattr(ob, "_place", lambda slug, user: here)
    monkeypatch.setattr(ex, "_RUNNING", {})

    async def refused(coro) -> str:
        with pytest.raises(HTTPException) as e:
            await coro
        assert e.value.status_code == 429
        return str(e.value.detail)

    assert "training allowance" in await refused(ex.start("helpdesk", ex.StartBody(), user={}))
    stopped = ex.ExamJob(id="e1", agent="helpdesk", state="stopped", questions=[{"id": "q1"}])
    monkeypatch.setattr(ex, "_exam", lambda slug, exam_id: stopped)
    assert "training allowance" in await refused(ex.resume("helpdesk", "e1", user={}))
    assert "training allowance" in await refused(pr._can_ask("u1", "helpdesk"))
    assert "training allowance" in await refused(pr.suggest("helpdesk", pr.SuggestBody(), user={}))
    # A lesson isn't drafted: their words go as a rule.
    got = await ob.draft_lesson("helpdesk", ob.DraftBody(said="Answer in English."), user={})
    assert got == {"kind": "rule", "text": "Answer in English.", "always": False, "drafted": False}


async def test_the_training_check_reads_the_training_allowance(fd_db):
    from captain_claw.flight_deck import agent_preset as ap

    u = await _user(fd_db, tokens_per_day=10, training_tokens_per_day=10)
    await usage_quota.record_tokens(fd_db, u["id"], 10)
    assert await ap._quota_spent(u["id"]) and not await ap._training_spent(u["id"])
    await usage_quota.record_tokens(fd_db, u["id"], 10, training=True)
    assert await ap._training_spent(u["id"])
    assert not await ap._training_spent("")


async def test_exams_practice_suggestions_and_drafts_run_as_training(monkeypatch):
    from captain_claw.flight_deck import agent_exam as ex
    from captain_claw.flight_deck import agent_onboarding as ob
    from captain_claw.flight_deck import agent_practice as pr
    from captain_claw.flight_deck import agent_preset as ap

    seen: list[tuple[str, bool, bool]] = []

    def note(what: str) -> None:
        seen.append((what, usage_quota.in_training(), usage_quota.agent_training("helpdesk")))

    async def fine(_uid, *_a, **_k):
        return False

    async def reader(*_a):
        return {"model": "m", "agent": "helpdesk"}

    async def choose(*_a):
        return {"model": "m", "agent": "helpdesk"}, ""

    async def run_exam(job, reader, workspace):
        note("exam")

    async def answer(slug, name, task_id, attempt_id, text):
        note("practice")

    class _Reply:
        def __init__(self, text: str) -> None:
            self.text = text

    async def call(reader, system, prompt, owner_id, job, max_tokens):
        note(job.id)
        return _Reply(json.dumps({"kind": "rule", "text": "Answer in English."}))

    class _Src:
        file, text = "handbook.md", "Refunds take 14 days."

    async def sources(slug, workspace, owner_id=""):
        return [_Src()]

    here = ("u1", {"name": "Helpdesk"}, Path("/nowhere"))
    monkeypatch.setattr(ap, "_training_spent", fine)
    monkeypatch.setattr(ap, "choose_reader", choose)
    monkeypatch.setattr(ap, "_call", call)
    monkeypatch.setattr(ex, "_place", lambda slug, user: here)
    monkeypatch.setattr(pr, "_place", lambda slug, user: here)
    monkeypatch.setattr(ob, "_place", lambda slug, user: here)
    monkeypatch.setattr(ex, "_reader", reader)
    monkeypatch.setattr(ex, "run_exam", run_exam)
    monkeypatch.setattr(ex, "save", lambda job: None)
    monkeypatch.setattr(ex, "_RUNNING", {})
    monkeypatch.setattr(ex, "sources", sources)
    monkeypatch.setattr(ex, "sample", lambda srcs, n, focus, seed: [{"score": 1}])
    monkeypatch.setattr(ex, "writing_prompt", lambda picks, text_of: "Write tasks.")
    monkeypatch.setattr(ex, "parse_questions", lambda text, picks: [])
    monkeypatch.setattr(pr, "_answer", answer)
    monkeypatch.setattr(pr, "_RUNNING", {})

    await ex.start("helpdesk", ex.StartBody(), user={})
    await ex._RUNNING.pop("helpdesk").task
    stopped = ex.ExamJob(id="e1", agent="helpdesk", state="stopped", questions=[{"id": "q1"}])
    monkeypatch.setattr(ex, "_exam", lambda slug, exam_id: stopped)
    await ex.resume("helpdesk", "e1", user={})
    await ex._RUNNING.pop("helpdesk").task
    attempt = pr._start("helpdesk", "Helpdesk", {"id": "t1", "task": "A refund after 20 days?"})
    await pr._RUNNING[f"helpdesk/t1/{attempt['id']}"]
    assert await pr.suggest("helpdesk", pr.SuggestBody(), user={}) == {"tasks": []}
    got = await ob.draft_lesson("helpdesk", ob.DraftBody(said="Answer in English."), user={})
    assert got["drafted"] is True
    assert seen == [("exam", True, True), ("exam", True, True), ("practice", True, True),
                    ("suggest", True, True), ("draft", True, True)]
    assert not usage_quota.in_training()
