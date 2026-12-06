"""A public agent's visitor's scheduled tasks (public_schedules.py).

* **Rules.** A schedule in the deck's syntax, no more often than hourly, not
  in the past; at most MAX_PER_VISITOR; the page's owner can turn it off.
* **The agent** sets them up, lists, pauses, resumes and deletes them through
  the visitor turn's grant, and only on a visitor's turn.
* **The visitor** sees theirs on the page and pauses, resumes, runs and
  deletes them; they go with the code.
* **No one else sees them**: another visitor, a deck user, an admin, an
  auth-off deck's one user, the agent on another visitor's turn, the agent's
  export, its setup summary, the task board, the deck's idle pause.
* **A run** is the visitor's message in their chat through the visitor
  socket's every check: the reply stays in their chat (no run log keeps it);
  a busy chat, a revoked code or a page that's gone stop or skip it.
"""

# ruff: noqa: F811 — the fixtures come from test_public_agents
from __future__ import annotations

import time

import pytest

from captain_claw.flight_deck import fd_scheduler as fs
from captain_claw.flight_deck import public_schedules as ps
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck.auth import create_access_token
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    HELPER_TOK,
    HTTP_FD,
    OTHER,
    REF,
    _client,
    _hdr,
)
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _agent_client,
    _bearer,
    _codes,
    _guest_id,
    _guest_token,
    _open_visitor,
    _publish,
    _set,
    _visitor_token,
    pdeck,
    pws,
)

TASKS = f"/fd/public/a/{SLUG}/schedules"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """The deck's scheduler, in this test's folder."""
    s = fs.SchedulerStore(tmp_path / "scheduler.db")
    monkeypatch.setattr(fs, "_STORE", s)
    return s


async def _grant(db, code_id: str, lane: str = "A") -> tuple[dict, dict]:
    """The agent's headers and params on the visitor's turn."""
    guest = await _guest_id(db, code_id)
    tok = sg.mint(agent_ref=REF, owner=ADMIN, speaker=guest, lane=lane, turn="t1",
                  conn_id="c1", public=True)
    assert tok
    return {"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: tok}, {sg.MEMBER_MARKER_PARAM: "1"}


# ── Rules ────────────────────────────────────────────────────────────────


def test_a_schedule_repeats_at_most_hourly_and_never_in_the_past():
    assert ps.check_schedule("  daily   08:00 ", "Europe/Zagreb") == "daily 08:00"
    assert ps.check_schedule("every 2h", "") == "every 2h"
    assert ps.check_schedule("every 60m", "") == "every 60m"
    for bad, why in (("every 30m", ps.TOO_OFTEN), ("every 59m", ps.TOO_OFTEN),
                     ("once 2020-01-01T08:00", ps.PAST)):
        with pytest.raises(ps.ScheduleRefused, match=why):
            ps.check_schedule(bad, "")
    with pytest.raises(ps.ScheduleRefused):
        ps.check_schedule("whenever you like", "")
    with pytest.raises(ps.ScheduleRefused):
        ps.check_schedule("daily 25:00", "")


def test_when_in_plain_words():
    assert ps.when("daily 8:05") == "Every day at 08:05"
    assert ps.when("weekdays 07:30") == "Weekdays at 07:30"
    assert ps.when("weekly mon,fri 18:00") == "Mondays and Fridays at 18:00"
    assert ps.when("weekly tue 09:00") == "Tuesdays at 09:00"
    assert ps.when("every 1d") == "Every day"
    assert ps.when("every 6h") == "Every 6 hours"
    assert ps.when("in 2h") == ps.when("once 2026-12-24T09:00") == "Once"


def test_a_time_zone_is_a_real_one():
    assert ps.clean_tz("Europe/Zagreb") == "Europe/Zagreb"
    for bad in ("", "Mars/Olympus", "../etc", None, 42, "x" * 100):
        assert ps.clean_tz(bad) == ""


def test_the_agent_route_is_grant_aware_for_visitors():
    assert ps.GRANT_AWARE <= sg.GRANT_AWARE_PATHS
    assert ps.GRANT_AWARE <= sg.GUEST_GRANT_PATHS


async def test_the_decks_scheduler_api_never_makes_one():
    class Body:
        async def json(self):
            return {"delivery_kind": "Visitor", "prompt": "x", "schedule": "daily 08:00"}

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        await fs._json_object(Body())
    assert exc.value.status_code == 400


# ── The agent sets them up ───────────────────────────────────────────────


class TestTheAgent:
    async def test_create_list_pause_resume_delete(self, pdeck):
        async with _client() as c:
            await _publish(c, settings={"title": "Ask Ana"})
            (code,) = await _codes(c)
            page = _bearer(await _guest_token(c, code["code"]))
            guest = await _guest_id(pdeck.db, code["id"])
            await ps.remember_tz(pdeck.db, guest, "Europe/Zagreb")
            h, q = await _grant(pdeck.db, code["id"], lane="B")
            async with _agent_client() as agent:
                async def call(**body):
                    return await agent.post(ps.AGENT_PATH, headers=h, params=q, json=body)

                r = await call(action="list")
                assert r.status_code == 200, r.text
                assert r.json() == {"tasks": [], "max": ps.MAX_PER_VISITOR, "tz": "Europe/Zagreb",
                                    "allowed": True}
                r = await call(action="create", name="Tide times", schedule="weekdays 07:30",
                               message="Give me today's tide times for Split.")
                assert r.status_code == 200, r.text
                assert "Tide times — Weekdays at 07:30" in r.json()["task"]

                # It's the visitor's, in the chat it was set up from, in their zone.
                (job,) = ps.mine(guest)
                assert (job["delivery_kind"], job["owner_id"], job["tz"]) == ("visitor", guest, "Europe/Zagreb")
                assert job["agent_slug"] == "helper" and job["next_run_at"]
                assert ps._delivery(job) == {"ref": REF, "lane": "B", "code": code["id"]}

                # The visitor sees it on the page.
                (task,) = (await c.get(TASKS, headers=page)).json()["tasks"]
                assert (task["name"], task["when"], task["agent"], task["lane"], task["on"]) == (
                    "Tide times", "Weekdays at 07:30", "Ask Ana", "B", True)
                assert task["prompt"] == "Give me today's tide times for Split." and task["next"]

                handle = job["id"][:8]
                assert "paused" in (await call(action="pause", id=handle)).json()["task"]
                assert ps.find(guest, job["id"])["enabled"] == 0
                assert "on" in (await call(action="resume", id=handle)).json()["task"]
                assert ps.find(guest, job["id"])["next_run_at"]
                assert (await call(action="delete", id="zz")).status_code == 422
                assert (await call(action="explode", id=handle)).status_code == 400
                assert (await call(action="delete", id=handle)).status_code == 200
                assert ps.mine(guest) == []

    async def test_refusals(self, pdeck, monkeypatch):
        monkeypatch.setattr(ps, "MAX_PER_VISITOR", 1)
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            h, q = await _grant(pdeck.db, code["id"])
            async with _agent_client() as agent:
                async def create(**body):
                    return await agent.post(ps.AGENT_PATH, headers=h, params=q,
                                            json={"action": "create", "name": "t", "message": "Do it",
                                                  **body})

                r = await create(schedule="every 15m")
                assert r.status_code == 422 and r.json()["detail"] == ps.TOO_OFTEN
                assert (await create(schedule="daily 08:00", message="")).status_code == 422
                assert (await create(schedule="daily 08:00", timezone="Nowhere/Land")).status_code == 200
                r = await create(schedule="daily 09:00")
                assert r.status_code == 422 and r.json()["detail"] == ps.TOO_MANY

                # The owner turns it off for the page.
                r = await _set(c, settings={"schedules": False})
                assert r.status_code == 200, r.text
                monkeypatch.setattr(ps, "MAX_PER_VISITOR", 5)
                r = await create(schedule="daily 10:00")
                assert r.status_code == 422 and r.json()["detail"] == ps.OFF_DETAIL
                listed = (await agent.post(ps.AGENT_PATH, headers=h, params=q,
                                           json={"action": "list"})).json()
                assert listed["allowed"] is False
                page = _bearer(await _guest_token(c, code["code"]))
                assert (await c.get(TASKS, headers=page)).json()["allowed"] is False
                assert (await c.get(f"/fd/public/a/{SLUG}")).json()["schedules"] is False

    async def test_only_on_a_visitors_turn(self, pdeck):
        async with _client() as c:
            await _publish(c)
            async with _agent_client() as agent:
                r = await agent.post(ps.AGENT_PATH, headers={"X-Agent-Auth": HELPER_TOK},
                                     json={"action": "list"})
                assert r.status_code == 403 and r.json()["detail"] == ps.NOT_A_VISITOR


# ── The visitor keeps them ───────────────────────────────────────────────


async def _task(db, code: dict, **kw) -> dict:
    guest = await _guest_id(db, code["id"])
    return await ps.create(db, guest_id=guest, ref=REF, lane="A", code_id=code["id"],
                           agent_slug="helper", name=kw.get("name", "Tides"),
                           prompt=kw.get("prompt", "Tide times, please."),
                           schedule=kw.get("schedule", "daily 08:00"))


class TestTheVisitor:
    async def test_pause_resume_delete_and_only_their_own(self, pdeck):
        async with _client() as c:
            await _publish(c)
            mine, theirs = await _codes(c, count=2)
            page = _bearer(await _guest_token(c, mine["code"]))
            job = await _task(pdeck.db, mine)
            other = await _task(pdeck.db, theirs)

            (task,) = (await c.get(TASKS, headers=page)).json()["tasks"]
            assert task["id"] == job["id"]
            r = await c.post(f"{TASKS}/{job['id']}/pause", headers=page)
            assert r.status_code == 200 and r.json()["tasks"][0]["on"] is False
            r = await c.post(f"{TASKS}/{job['id']}/resume", headers=page)
            assert r.json()["tasks"][0]["on"] is True and r.json()["tasks"][0]["next"]
            assert (await c.post(f"{TASKS}/{job['id']}/explode", headers=page)).status_code == 404
            # Another visitor's: not there for them.
            assert (await c.post(f"{TASKS}/{other['id']}/pause", headers=page)).status_code == 404
            assert (await c.delete(f"{TASKS}/{other['id']}", headers=page)).status_code == 404
            assert (await c.get(TASKS)).status_code == 401
            r = await c.delete(f"{TASKS}/{job['id']}", headers=page)
            assert r.status_code == 200 and r.json()["tasks"] == []
            assert fs.get_store().get(other["id"]) is not None

    async def test_they_go_with_the_code(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            await _task(pdeck.db, code)
            r = await c.delete(f"/fd/public-agents/codes/{code['id']}", headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert ps.mine(guest) == []


# ── No one else sees them ────────────────────────────────────────────────


def _deck_job(owner: str) -> dict:
    """A deck user's own task on the same agent (the export and the setup
    summary list it)."""
    return fs.get_store().create(owner_id=owner, name="Inbox digest", schedule="daily 07:00",
                                 prompt="Summarise my inbox", agent_slug="helper", delivery_kind="agent",
                                 delivery={"chat": True})


def _old_run(job: dict) -> None:
    """A run row as one kept before visitor runs kept none: still never shown."""
    store = fs.get_store()
    rid = store.start_run(job, "manual")
    store.finish_run(rid, status="ok", result="High tide 09:12.")


class TestNoOneElse:
    async def test_the_decks_scheduler_api_reaches_none(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            job = await _task(pdeck.db, code)
            _old_run(job)
            jid = job["id"]
            callers = {
                "another user": _hdr(OTHER),
                "the agent's owner": _hdr(ADMIN),
                "an admin": {"Authorization": f"Bearer {create_access_token(ADMIN, 'admin')}"},
                # Even a deck session in the guest's own name: theirs only on their page.
                "the guest as a deck user": _hdr(guest),
            }
            for who, h in callers.items():
                listed = (await c.get("/scheduler/jobs", headers=h)).json()
                assert jid not in {j["id"] for j in listed}, who
                assert (await c.get(f"/scheduler/jobs/{jid}", headers=h)).status_code == 404, who
                r = await c.patch(f"/scheduler/jobs/{jid}", headers=h, json={"schedule": "every 1h"})
                assert r.status_code == 404, who
                assert (await c.post(f"/scheduler/jobs/{jid}/run", headers=h)).status_code == 404, who
                assert (await c.delete(f"/scheduler/jobs/{jid}", headers=h)).status_code == 404, who
                assert (await c.get("/scheduler/runs", headers=h, params={"job_id": jid})).status_code == 404
                runs = (await c.get("/scheduler/runs", headers=h, params={"q": "tide"})).json()
                assert runs == [], who
            # A visitor's own page token is no deck session at all.
            page = await _guest_token(c, code["code"])
            r = await c.get("/scheduler/jobs", headers=_bearer(page))
            assert r.status_code == 401
            assert fs.get_store().get(jid)["schedule"] == "daily 08:00"

    async def test_an_auth_off_decks_one_user_sees_none(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            job = await _task(pdeck.db, code)
            _old_run(job)
            mine = _deck_job("")
            monkeypatch.setenv("FD_AUTH_ENABLED", "false")
            listed = {j["id"] for j in (await c.get("/scheduler/jobs")).json()}
            assert mine["id"] in listed and job["id"] not in listed
            assert (await c.get(f"/scheduler/jobs/{job['id']}")).status_code == 404
            assert (await c.post(f"/scheduler/jobs/{job['id']}/run")).status_code == 404
            assert (await c.get("/scheduler/runs", params={"q": "tide"})).json() == []
            assert fs.get_store().list() == [fs.get_store().get(mine["id"])]

    async def test_another_visitor_and_their_agent_turn(self, pdeck):
        async with _client() as c:
            await _publish(c)
            mine, theirs = await _codes(c, count=2)
            job = await _task(pdeck.db, mine, name="Berth fee", prompt="Remind me about the fee.")
            # Their page: none of it.
            page = _bearer(await _guest_token(c, theirs["code"]))
            assert (await c.get(TASKS, headers=page)).json()["tasks"] == []
            for action in ("pause", "resume", "run"):
                assert (await c.post(f"{TASKS}/{job['id']}/{action}", headers=page)).status_code == 404
            # The agent on their turn: none of it, not by its full id either.
            h, q = await _grant(pdeck.db, theirs["id"])
            async with _agent_client() as agent:
                async def call(**body):
                    return await agent.post(ps.AGENT_PATH, headers=h, params=q, json=body)

                listed = (await call(action="list")).json()
                assert listed["tasks"] == [] and "Berth fee" not in str(listed)
                for action in ("pause", "resume", "delete"):
                    r = await call(action=action, id=job["id"])
                    assert r.status_code == 422 and r.json()["detail"] == ps.NOT_YOURS
                # Short ids don't reach further than their own tasks.
                await _task(pdeck.db, theirs)
                assert (await call(action="delete", id="job_")).status_code == 422
            kept = fs.get_store().get(job["id"])
            assert kept["enabled"] == 1 and kept["owner_id"] == await _guest_id(pdeck.db, mine["id"])

    async def test_the_agents_export_setup_and_the_decks_idle_pause(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import agent_idle, agent_skills, idle_pause
        from captain_claw.flight_deck.agent_bundle import export

        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            job = await _task(pdeck.db, code, name="Berth fee", prompt="Remind me about the fee.")
            own = _deck_job(ADMIN)
            for owner in (ADMIN, ""):  # signed in, and a deck without sign-in
                monkeypatch.setenv("FD_AUTH_ENABLED", "true" if owner else "false")
                jobs, _flows = export._schedules(owner, "helper")
                assert [j["name"] for j in jobs] == ["Inbox digest"], owner
                assert [j["name"] for j in agent_skills._scheduled("helper", owner)] == ["Inbox digest"]
            monkeypatch.setenv("FD_AUTH_ENABLED", "true")
            # The deck's idle pause is about deck users: a visitor's has its own (away).
            assert idle_pause._pause_deck_tasks(guest, away=10**9, days=1) == []
            assert fs.get_store().get(job["id"])["enabled"] == 1
            # Still woken for: the agent is up when it's due (only its time is read).
            assert agent_idle._scheduler_next_runs()["helper"] == min(job["next_run_at"], own["next_run_at"])


# ── A run: the visitor's message, through every check ────────────────────


def _make_task(pws, **kw) -> tuple[str, dict]:
    token = _visitor_token(pws, name="Ana")
    job = pws.portal.call(lambda: _task(pws.db, pws.code, **kw))
    return token, job


def _run_now(pws, token: str, job: dict) -> None:
    r = pws.client.post(f"{HTTP_FD}{TASKS}/{job['id']}/run", headers=_bearer(token))
    assert r.status_code == 200, r.text


def _wait_status(job_id: str, timeout: float = 10.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        job = fs.get_store().get(job_id)
        if job and job.get("last_status") and job["id"] not in fs._IN_FLIGHT:
            return job
        time.sleep(0.05)
    raise AssertionError(f"no run result: {fs.get_store().get(job_id)}")


class TestARun:
    def test_the_visitors_message_and_the_agents_reply(self, pws):
        token, job = _make_task(pws, name="Tides", prompt="Tide times for Split, please.")
        _run_now(pws, token, job)
        frames = pws.agent.wait_frames(2)
        ctx, chat = frames[0], frames[-1]
        assert ctx["type"] == "fd_speaker_context" and "Ana" in ctx["profile_full"]
        assert chat["type"] == "chat"
        assert chat["content"] == f"{ps.MARK}Tides\n\nTide times for Split, please."
        assert chat.get(sg.CHAT_GRANT_FIELD)  # the visitor's turn, with its grant
        # As the visitor: their speaker id, their lane.
        assert pws.agent.requests[-1]["payload"]["lane"] == "A"
        idx = len(pws.agent.conns) - 1
        pws.agent.push(idx, {"type": "chat_message", "role": "assistant", "content": "High tide 09:12."})
        pws.agent.push(idx, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
        done = _wait_status(job["id"])
        # The reply is in their chat, and nowhere in the deck's scheduler.
        assert (done["last_status"], done["last_result"]) == ("ok", "")
        assert fs.get_store().list_runs(job_id=job["id"]) == []
        conn = fs.get_store()._conn_or_open()
        assert conn.execute("SELECT COUNT(*) FROM scheduler_runs").fetchone()[0] == 0

    def test_a_busy_chat_is_skipped(self, pws, monkeypatch):
        monkeypatch.setattr(ps, "BUSY_TRIES", 1)
        pws.agent.extra_welcome = {"busy": True}
        token, job = _make_task(pws)
        _run_now(pws, token, job)
        done = _wait_status(job["id"])
        assert done["last_status"] == "skipped:busy" and done["enabled"] == 1
        assert not [f for f in pws.agent.frames if f[1].get("type") == "chat"]

    def test_a_revoked_code_stops_it(self, pws):
        token, job = _make_task(pws)
        r = pws.client.patch(f"{HTTP_FD}/fd/public-agents/codes/{pws.code['id']}",
                             json={"active": False}, headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        pws.portal.call(lambda: fs.run_job(job, trigger="scheduled"))
        done = fs.get_store().get(job["id"])
        assert done["last_status"] == "skipped:code-revoked" and done["enabled"] == 0
        assert not [f for f in pws.agent.frames if f[1].get("type") == "chat"]

    def test_a_visitor_away_too_long_has_it_paused(self, pws, monkeypatch):
        from captain_claw.flight_deck import idle_pause

        token, job = _make_task(pws)

        async def seven() -> int:
            return 7

        monkeypatch.setattr(idle_pause, "pause_days", seven)
        old = "2020-01-01T00:00:00+00:00"
        pws.portal.call(lambda: pws.db._db.execute(
            "UPDATE public_codes SET last_seen_at = ? WHERE id = ?", (old, pws.code["id"])))
        pws.portal.call(pws.db._db.commit)
        pws.portal.call(lambda: fs.run_job(job, trigger="scheduled"))
        done = fs.get_store().get(job["id"])
        assert done["last_status"] == "skipped:away" and done["enabled"] == 0
