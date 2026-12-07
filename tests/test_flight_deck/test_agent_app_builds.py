# ruff: noqa: F811 — `deck` and `agent` are fixtures imported from other tests
"""App builds (``agent_app_builds.py``): Code's pipeline writes an agent app.

Code's turns are fakes here (``code_routes.message`` plans, ``_approve_and_build``
writes the app), so these tests cover what the app build adds: the folder and
its brief, the app check as the project's test gate, the full pipeline for a
first build, a change as one more turn, debugging a quick change that broke the
check, what the editor reads back, who may see a build, the limits, and stop.
The browser part of the final check is left out (``test_app_check.py`` has it).
"""

from __future__ import annotations

import asyncio
import subprocess

import pytest

from captain_claw.flight_deck import agent_app_builds as builds
from captain_claw.flight_deck import app_check
from captain_claw.flight_deck import code_routes as code
from test_flight_deck.test_agent_apps import agent  # noqa: F401
from test_flight_deck.test_agent_sharing import OTHER, OWNER, REF, _client, _hdr, deck  # noqa: F401
from test_flight_deck.test_app_check import GOOD

EDITED = GOOD.replace("<h1>Workouts</h1>", "<h1>My workouts</h1>")


class FakeCode:
    """Code's turns: plan, then build (index.html), each with its progress."""

    def __init__(self, *, size: str = "big", gate: asyncio.Event | None = None):
        self.size = size
        self.gate = gate
        self.messages: list[code.MessageReq] = []
        self.approved: list[str] = []
        self.loops: list[dict] = []

    async def message(self, body, request, user):
        self.messages.append(body)
        _s, repo, sdir, pkey = code._sctx(str(user["id"]), body.project, body.session)
        code._progress_start(pkey)
        code._usage_reset(pkey)
        code._cancel_clear(pkey)
        code._append_chat(sdir, "user", body.text)
        code._phase(pkey, "Routing")
        if self.gate:
            await self.gate.wait()
        try:
            if code._cancelled(pkey):
                code._append_chat(sdir, "assistant", "⏹ Stopped by user.", kind="note")
                return {"status": "idle"}
            if body.size == "big" or self.size == "big":
                code._phase(pkey, "Planning (architect)")
                code._progress(pkey, "action", "Architect → write: .plans/app.md", agent="Architect",
                               tool="write")
                code._append_chat(sdir, "assistant", "1. Manifest\n2. Form\n3. List", kind="plan",
                                  archetype="architect")
                return {"status": "awaiting_plan", "plan": "1. Manifest"}
            code._phase(pkey, "Code Implementer working")
            (repo / "index.html").write_text(EDITED.replace("My workouts", "Quick"))
            code._append_chat(sdir, "assistant", "Changed the title.", archetype="code-implementer",
                              size="small")
            return {"message": {}, "route": {"size": "small"}}
        finally:
            code._persist_trace(pkey, sdir, "turn")
            code._progress_done(pkey)

    async def approve(self, owner, project, session_id, req, user, intent, out, *, note):
        _s, repo, sdir, pkey = code._sctx(owner, project, session_id)
        self.approved.append(note)
        code._progress_start(pkey)
        code._append_chat(sdir, "user", note, kind="approval")
        code._phase(pkey, "Building")
        (repo / "index.html").write_text(GOOD)
        code._phase(pkey, "Reviewing")
        code._phase(pkey, "Running tests")
        code._progress(pkey, "note", "✓ tests passed")
        code._append_chat(sdir, "assistant", "Built the workout log.", archetype="code-implementer")
        code._persist_trace(pkey, sdir, "build")
        code._progress_done(pkey)

    async def build_loop(self, *args, **kw):
        self.loops.append(kw)


@pytest.fixture
def fake(monkeypatch, deck):
    f = FakeCode()
    monkeypatch.setattr(code, "message", f.message)
    monkeypatch.setattr(code, "_approve_and_build", f.approve)
    monkeypatch.setattr(code, "_run_build_loop", f.build_loop)

    async def no_browser(html, manifest, report):
        report.notes.append("no browser in this test")

    monkeypatch.setattr(app_check, "check_in_browser", no_browser)
    builds._RUNNING.clear()
    return f


async def _settle(uid: str = OWNER) -> None:
    for _ in range(500):
        if not builds._RUNNING.get(uid):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the build never finished")


async def _start(c, who: str = OWNER, **body) -> dict:
    r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "a workout log", **body},
                     headers=_hdr(who))
    assert r.status_code == 200, r.text
    return r.json()["build"]


async def _status(c, build_id: str, who: str = OWNER, ref: str = REF):
    return await c.get(f"/fd/agent-apps/builds/{build_id}", params={"ref": ref}, headers=_hdr(who))


def _git_log(repo) -> str:
    return subprocess.run(["git", "log", "--format=%s"], cwd=repo, capture_output=True, text=True).stdout


class TestABuild:
    async def test_a_first_build_runs_the_full_pipeline(self, fake, agent):
        async with _client() as c:
            build = await _start(c)
            assert build["status"] == "running" and build["title"] == "App: a workout log"
            await _settle()
            [msg] = fake.messages
            assert msg.size == "big" and msg.project == builds.PROJECT and msg.session == build["id"]
            assert "Read `APP.md` first" in msg.text and msg.text.endswith("The app: a workout log")
            assert fake.approved == ["✓ Plan approved for the app build — building."]

            r = await _status(c, build["id"])
            assert r.status_code == 200, r.text
            done = r.json()["build"]
            assert done["status"] == "done"
            assert done["html"] == GOOD and done["manifest"]["table"] == "app_workouts"
            assert done["check"]["ok"] is True and done["check"]["notes"] == ["no browser in this test"]
            phases = [e["message"] for e in done["log"] if e["stage"] == "phase"]
            assert phases == ["Routing", "Planning (architect)", "Building", "Reviewing", "Running tests"]
            assert done["phase"] == "Running tests"
            assert any(e.get("agent") == "Architect" and e.get("tool") == "write" for e in done["log"])
            kinds = [(m["role"], m["kind"]) for m in done["messages"]]
            assert ("assistant", "plan") in kinds and ("user", "approval") in kinds

            r = await c.get("/fd/agent-apps/builds", params={"ref": REF}, headers=_hdr(OWNER))
            assert [b["id"] for b in r.json()["builds"]] == [build["id"]]

    async def test_the_folder_and_its_test_gate(self, fake, agent, deck):
        async with _client() as c:
            build = await _start(c)
            await _settle()
        _s, repo, _sdir, _pkey = code._sctx(OWNER, builds.PROJECT, build["id"])
        assert repo.name.startswith("helper-")
        brief = (repo / "APP.md").read_text()
        assert builds.check_command() in brief and "window.captain is ready" in brief
        assert "[app] the brief" in _git_log(repo)
        quality = code._load_quality(OWNER, builds.PROJECT)
        assert quality.test_gate and quality.test_command == builds.check_command()
        assert "-m captain_claw.flight_deck.app_check index.html" in quality.test_command

    async def test_changing_a_saved_app_starts_from_its_html(self, fake, agent):
        async with _client() as c:
            build = await _start(c, html=EDITED)
            await _settle()
        [msg] = fake.messages
        assert msg.size == "" and msg.text.startswith("Change the app in `index.html`")
        assert "Keep the manifest's table" in msg.text
        _s, repo, _sdir, _pkey = code._sctx(OWNER, builds.PROJECT, build["id"])
        assert "the app as it is" in _git_log(repo)


class TestChangeIt:
    async def test_one_more_turn_on_the_app_as_the_editor_has_it(self, fake, agent):
        async with _client() as c:
            build = await _start(c)
            await _settle()
            again = await _start(c, build=build["id"], description="add notes", html=EDITED)
            assert again["id"] == build["id"]
            await _settle()
        assert len(fake.messages) == 2 and fake.messages[1].text.startswith("Change the app")
        _s, repo, _sdir, _pkey = code._sctx(OWNER, builds.PROJECT, build["id"])
        assert "[owner] the app as the editor has it" in _git_log(repo)

    async def test_a_quick_change_that_breaks_the_check_is_debugged(self, fake, agent, monkeypatch):
        async with _client() as c:
            build = await _start(c)
            await _settle()
            fake.size = "small"
            ran = []

            async def failing(repo, command, **kw):
                ran.append(command)
                return {"ran": True, "ok": False, "command": command, "output": "App check: FAILED (1 error(s))"}

            monkeypatch.setattr(builds.code_verify, "run_tests", failing)
            await _start(c, build=build["id"], description="rename it")
            await _settle()
        assert ran == [builds.check_command()]
        [loop] = fake.loops
        assert loop["seed_fixer"] == "debugger" and "App check: FAILED" in loop["seed_fix"]

    async def test_a_quick_change_that_passes_is_left_alone(self, fake, agent, monkeypatch):
        async with _client() as c:
            build = await _start(c)
            await _settle()
            fake.size = "small"

            async def passing(repo, command, **kw):
                return {"ran": True, "ok": True, "command": command, "output": ""}

            monkeypatch.setattr(builds.code_verify, "run_tests", passing)
            await _start(c, build=build["id"], description="rename it")
            await _settle()
        assert fake.loops == []


class TestWhoAndHowMany:
    async def test_only_the_owner_of_that_agent(self, fake, agent):
        async with _client() as c:
            r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "x"},
                             headers=_hdr(OTHER))
            assert r.status_code == 404
            build = await _start(c)
            await _settle()
            assert (await _status(c, build["id"], who=OTHER)).status_code == 404
            other_ref = REF[:-1] + ("0" if REF[-1] != "0" else "1")
            assert (await _status(c, build["id"], ref=other_ref)).status_code == 404
            with pytest.raises(builds.apps.AppError):          # the owner's, but another agent's
                builds._session(OWNER, build["id"], other_ref)
            for bad in ("nope", "a.b", "a" * 30):
                assert (await _status(c, bad)).status_code == 404
            r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "x", "build": "nope"},
                             headers=_hdr(OWNER))
            assert r.status_code == 404

    async def test_limits(self, fake, agent):
        async with _client() as c:
            r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "  "},
                             headers=_hdr(OWNER))
            assert r.status_code == 400 and r.json()["detail"] == builds.NO_DESCRIPTION
            r = await c.post("/fd/agent-apps/builds",
                             json={"ref": REF, "description": "x", "html": "x" * (builds.apps.HTML_MAX + 1)},
                             headers=_hdr(OWNER))
            assert r.status_code == 400
            builds._RUNNING[OWNER] = {"a", "b"}
            r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "x"},
                             headers=_hdr(OWNER))
            assert r.status_code == 429 and r.json()["detail"] == builds.TOO_MANY
            builds._RUNNING[OWNER] = set()

    async def test_a_running_build_takes_no_second_turn_and_stops(self, fake, agent):
        fake.gate = asyncio.Event()
        async with _client() as c:
            build = await _start(c)
            r = await c.post("/fd/agent-apps/builds", json={"ref": REF, "description": "x", "build": build["id"]},
                             headers=_hdr(OWNER))
            assert r.status_code == 409 and r.json()["detail"] == builds.BUSY
            running = (await _status(c, build["id"])).json()["build"]
            assert running["status"] == "running" and "html" not in running and running["check"] is None
            assert running["phase"] == "Routing"
            r = await c.post(f"/fd/agent-apps/builds/{build['id']}/stop", params={"ref": REF},
                             headers=_hdr(OWNER))
            assert r.json() == {"stopping": True}
            fake.gate.set()
            await _settle()
            stopped = (await _status(c, build["id"])).json()["build"]
            assert stopped["status"] == "done" and stopped["html"] == "" and stopped["check"] is None
            assert any("Stopped by user" in m["text"] for m in stopped["messages"])
            assert fake.approved == []
            r = await c.post(f"/fd/agent-apps/builds/{build['id']}/stop", params={"ref": REF},
                             headers=_hdr(OWNER))
            assert r.json() == {"stopping": False}

    async def test_a_build_a_restart_cut_off_shows_stopped(self, fake, agent):
        async with _client() as c:
            build = await _start(c)
            await _settle()
            _s, _repo, sdir, _pkey = code._sctx(OWNER, builds.PROJECT, build["id"])
            code._write_state(sdir, {"status": "running"})
            assert (await _status(c, build["id"])).json()["build"]["status"] == "stopped"


class TestTheFullPipelineSwitch:
    async def test_big_skips_the_routers_sizing(self, deck, monkeypatch):
        """``MessageReq.size == "big"``: a job the router calls small still gets
        a plan from the architect (then the build loop)."""
        planned = []

        async def classify(*a, **k):
            return {"size": "small", "small_archetype": "code-implementer", "planner": "light-planner",
                    "title": "x", "why": "looks small", "domain": "frontend"}

        async def run_agent(request, user, pkey, repo, archetype_id, prompt, *a, **k):
            planned.append(archetype_id)
            return {"ok": True, "output": "1. do it"}

        async def archetypes(db, uid):
            return [{"id": i} for i in ("architect", "light-planner", "code-implementer")]

        async def tiers(db, uid):
            return {}, []

        async def reliability(db, uid):
            return {}

        monkeypatch.setattr(code, "_classify", classify)
        monkeypatch.setattr(code, "_run_agent", run_agent)
        monkeypatch.setattr(code, "merged_archetypes", archetypes)
        monkeypatch.setattr(code, "_load_owner_tiers", tiers)
        monkeypatch.setattr(code, "_load_reliability", reliability)
        monkeypatch.setattr(code, "_load_registry", lambda: {})
        project = code._ensure_project(OWNER, "p")
        folder = await code._ensure_folder(OWNER, project, "f")
        sess = code._ensure_session(OWNER, project, folder, "t", "web", extra={"app_ref": REF})
        assert code._sget(OWNER, project, sess["id"])["app_ref"] == REF
        user = {"id": OWNER}
        out = await code.message(code.MessageReq(project=project, session=sess["id"], text="x", size="big"),
                                 code._stub_request(OWNER), user)
        assert out["status"] == "awaiting_plan" and planned == ["architect"]
        assert out["route"]["size"] == "big" and out["route"]["why"] == "the full pipeline was asked for"
        planned.clear()
        out = await code.message(code.MessageReq(project=project, session=sess["id"], text="y"),
                                 code._stub_request(OWNER), user)
        assert planned == ["code-implementer"]
