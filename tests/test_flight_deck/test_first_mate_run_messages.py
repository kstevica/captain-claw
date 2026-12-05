"""The owner's messages to a First Mate run while it goes.

Pinned here:

* the owner writes to a run that is going: words, staged files, or both; the
  files go into its extra/ folder, the message is kept and shows in its activity
  and in its progress;
* a step whose worker is mid-turn gets it at once (the agent's ``btw`` frame, on
  the worker's own port and key, only while a turn is on), and says so; a worker
  between turns doesn't take it, and the steps after it still do;
* every later step, the planner, a fix round and the reviewers are told, as the
  owner's own words;
* a refused message (empty, too long, too many, a finished run, someone else's
  run) moves no file.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import websockets
from fastapi import FastAPI

from captain_claw.flight_deck import bat_loop, bat_messages, bat_routes, context_routes, crew_attach, crew_store, server
from captain_claw.flight_deck import first_mate_routes as routes
from captain_claw.flight_deck import first_mate_runs as runs
from captain_claw.flight_deck import first_mate_store as fm
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.flight_deck.bat_store import BatStore

BOB = {"id": "user-bob", "role": "user"}
EVE = {"id": "user-eve", "role": "user"}


@pytest.fixture(autouse=True)
def _no_register(monkeypatch):
    from captain_claw.flight_deck import tool_audit_routes
    monkeypatch.setattr(tool_audit_routes, "_data_dir", None)
    monkeypatch.setattr(tool_audit_routes, "_store", None)


@pytest.fixture(autouse=True)
def _no_live_workers():
    bat_messages._LIVE.clear()
    yield
    bat_messages._LIVE.clear()


@pytest.fixture
def home(tmp_path, monkeypatch):
    crew_store.set_root(tmp_path / "crew")
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "fd-data")
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", tmp_path / ".processes.json")
    monkeypatch.setattr(runs, "_watch", lambda run_id: None)
    yield tmp_path
    crew_store.set_root(None)


@pytest.fixture
def store(home, monkeypatch):
    s = fm.FirstMateStore(home / "first_mate.db")
    monkeypatch.setattr(fm, "_STORE", s)
    s.set_settings({"enabled": True, "admins_only": False})
    return s


@pytest.fixture
async def bat(home, monkeypatch):
    b = BatStore(home / "bat.db")
    await b.init()

    async def kick():
        return 0

    monkeypatch.setattr(bat_loop, "_STORE", b)
    monkeypatch.setattr(bat_loop, "kick", kick)
    monkeypatch.setattr(bat_loop, "_STOP_CHILDREN", None)
    yield b
    await b.close()


@pytest.fixture
async def worker():
    """A stand-in for a step's worker: its /ws takes ``btw`` the way the agent does
    (only while ``busy``), and keeps what it was handed."""
    state = {"busy": True, "got": [], "paths": []}

    async def handler(ws):
        state["paths"].append(ws.request.path)
        await ws.send(json.dumps({"type": "welcome"}))
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") != "btw":
                continue
            await ws.send(json.dumps({"type": "monitor", "tool_name": "shell"}))  # its turn goes on meanwhile
            running = state["busy"]
            if running or not msg.get("running_only"):
                state["got"].append(msg["content"])
            await ws.send(json.dumps({"type": "command_result", "command": "/btw", "busy": running}))

    async with websockets.serve(handler, "localhost", 0) as srv:
        state["port"] = next(s.getsockname()[1] for s in srv.sockets)
        yield state


def _client(user: dict) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(context_routes.router)
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: user
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://deck.test")


def _live(store, owner=BOB["id"]):
    f = store.create(owner, title="Dogfight game", charter="Build a small browser game.")
    return store.approve(f["id"], 1, f["draft"]["sha"], owner)


async def _paste(client, text: str, name: str = "") -> dict:
    got = await client.post("/fd/context/uploads/text", json={"text": text, "name": name})
    assert got.status_code == 201, got.text
    return got.json()


async def _say(client, run_id: str, **body) -> httpx.Response:
    return await client.post(f"/fd/first-mate/runs/{run_id}/messages", json=body)


async def test_the_step_working_now_gets_it_and_so_do_the_steps_after(store, bat, worker):
    f = _live(store)
    async with _client(BOB) as client:
        run = (await client.post(f"/fd/first-mate/factories/{f['id']}/run", json={})).json()
        bid = run["child_id"]
        bat_messages.worker_up(bid, "step-8", worker["port"], "tok-8")

        sketch = await _paste(client, "Planes are red, the sky is dusk.", "look")
        sent = await _say(client, run["id"], text="Make the enemy planes slower.", ids=[sketch["id"]])
        assert sent.status_code == 201, sent.text
        message = sent.json()["message"]
        assert message["text"] == "Make the enemy planes slower." and message["files"] == ["look.md"]
        assert message["told"] == ["step-8"]
        assert not crew_attach.staged_file("user-bob", sketch).exists()

        # the worker got it on its own port and key, with where the file is
        assert worker["paths"] == ["/ws?token=tok-8"]
        assert len(worker["got"]) == 1
        handed = worker["got"][0]
        assert "Make the enemy planes slower." in handed and f"vfs:bat-{bid[:8]}/extra/look.md" in handed

        # a worker between turns doesn't take it; the steps after it still do
        worker["busy"] = False
        later = (await _say(client, run["id"], text="Add a pause key.")).json()["message"]
        assert later["told"] == [] and len(worker["got"]) == 1
        bat_messages.worker_down(bid, "step-8", worker["port"])
        assert bat_messages.live_steps(bid) == []

        # files alone are a message too
        more = await _paste(client, "Sound: none.", "sound")
        alone = await _say(client, run["id"], ids=[more["id"]])
        assert alone.status_code == 201 and alone.json()["message"]["text"] == ""

        progress = (await client.get(f"/fd/first-mate/runs/{run['id']}/progress")).json()
        assert [m["text"] for m in progress["messages"]] == ["Make the enemy planes slower.", "Add a pause key.", ""]
        assert progress["messages"][0]["told"] == ["step-8"]
        owner = [e for e in progress["events"] if e["stage"] == "owner"]
        assert [(e["message"], e["files"], e["told"]) for e in owner] == [
            ("Make the enemy planes slower.", ["look.md"], ["step-8"]), ("Add a pause key.", [], []), ("", ["sound.md"], [])]

        data = (await client.get(f"/fd/first-mate/runs/{run['id']}/data")).json()
        assert [x["path"] for x in data["files"]] == ["look.md", "sound.md"]

    bat_run = await bat.get_run(bid)
    kept = await bat_messages.for_run(bid)
    prompt = bat_routes._build_step_prompt(bat_run, {"step_key": "step-9", "title": "Polish"}, [], messages=kept)
    assert "# Messages from the owner during this run" in prompt
    assert "Make the enemy planes slower." in prompt and "Add a pause key." in prompt
    assert f"vfs:bat-{bid[:8]}/extra/sound.md" in prompt and "the newest wins" in prompt
    assert "# Messages from the owner" not in bat_routes._build_step_prompt(bat_run, {"step_key": "s", "title": "S"}, [])
    # the reviewers judge against what the owner asked for while it ran
    vote = bat_routes._vote_prompt("correctness", "Build a game.", "game.html", bat_messages.judge_note(bat_run, kept))
    assert "Add a pause key." in vote and vote.index("Add a pause key.") < vote.index("# Delivered result")


async def test_what_a_run_wont_take(store, bat, monkeypatch):
    f = _live(store)
    async with _client(BOB) as client:
        run = (await client.post(f"/fd/first-mate/factories/{f['id']}/run", json={})).json()
        staged = await _paste(client, "Context.", "ctx")

        for body, why in (({}, "write something or attach a file"), ({"text": "   "}, "write something"),
                          ({"text": "x" * (bat_messages.TEXT_MAX + 1), "ids": [staged["id"]]}, "characters at most")):
            got = await _say(client, run["id"], **body)
            assert got.status_code == 400 and why in got.json()["detail"]
        assert crew_attach.staged_file("user-bob", staged).exists()  # a refused message moved nothing
        assert (await _say(client, run["id"], text=3)).status_code == 400
        assert (await _say(client, run["id"], ids="x")).status_code == 400
        assert (await _say(client, run["id"], text="hi", other=1)).status_code == 400

        monkeypatch.setattr(bat_messages, "PER_RUN", 1)
        assert (await _say(client, run["id"], text="one")).status_code == 201
        too_many = await _say(client, run["id"], text="two", ids=[staged["id"]])
        assert too_many.status_code == 400 and "1 messages at most" in too_many.json()["detail"]
        assert crew_attach.staged_file("user-bob", staged).exists()

    async with _client(EVE) as eve:
        theirs = await _paste(eve, "Eve's")
        assert (await _say(eve, run["id"], text="hello", ids=[theirs["id"]])).status_code == 404


async def test_a_finished_run_wont_but_a_stopped_one_will(store, bat, monkeypatch):
    f = _live(store)
    async with _client(BOB) as client:
        run = (await client.post(f"/fd/first-mate/factories/{f['id']}/run", json={})).json()
        await bat.set_status(run["child_id"], "cancelled")
        store.finish_run(run["id"], "cancelled")

        async def can_go_on(r):
            return ""

        monkeypatch.setattr(runs, "why_not_continue", can_go_on)
        assert (await _say(client, run["id"], text="When it goes on: skip the sound.")).status_code == 201

        async def cannot(r):
            return "only a run that stopped can go on"

        monkeypatch.setattr(runs, "why_not_continue", cannot)
        done = await _say(client, run["id"], text="Too late.")
        assert done.status_code == 400 and "it has finished" in done.json()["detail"]

    queued = store.start_run(f["id"])  # no Bat run yet
    assert await runs.why_not_message(queued) == "it hasn't started yet: send it once it has"


async def test_planning_and_fix_rounds_read_them(store, bat, monkeypatch):
    f = _live(store)
    async with _client(BOB) as client:
        run = (await client.post(f"/fd/first-mate/factories/{f['id']}/run", json={})).json()
        assert (await _say(client, run["id"], text="Use three.js, not canvas.")).status_code == 201
    bat_run = await bat.get_run(run["child_id"])
    seen: list[str] = []

    class Provider:
        async def complete(self, messages, **kw):
            seen.append(messages[-1].content)
            return type("R", (), {"content": '[{"step": "Build it", "after": []}]'})()

    async def tiers(db, owner):
        return {"reason": {"provider": "x", "model": "m"}}, []

    from captain_claw.flight_deck import basna_routes
    monkeypatch.setattr(basna_routes, "_load_owner_tiers", tiers)
    monkeypatch.setattr(bat_routes, "_creds_for", lambda t, prefer=("reason", "fast"): {"model": "m"})
    monkeypatch.setattr(bat_routes, "think_call", lambda creds, **kw: (Provider(), 1000))
    from captain_claw.flight_deck import auth
    monkeypatch.setattr(auth, "get_db", lambda: None)

    steps = await bat_routes._plan_steps(bat_run)
    assert steps and "Use three.js, not canvas." in seen[-1]
    fix = await bat_routes._bat_replan(bat_run, [], {"reason": "the planes don't fly"}, 1)
    assert fix and "Use three.js, not canvas." in seen[-1]


async def test_a_worker_that_isnt_there():
    bat_messages.worker_up("bat_x", "step-1", 1, "tok")  # nothing listens on port 1
    assert await bat_messages.tell("bat_x", "hello") == []
    assert await bat_messages.tell("bat_none", "hello") == []
