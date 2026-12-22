"""The channel between Flight Deck and Captain for Windows, end to end (W2, files in W3, live view in W4).

Starts the deck's own routes for the hands (``mac_hands.py``) on a spare port, with a database, data folder and
home of their own. Then starts the app against it (``--hands-link``: the real channel and the real gate, working
the app's own fixture window, with a stand-in answering the questions), and asks things of the PC the way an
agent does, through ``/fd/mac-hands/agent/act``.

Each answer is checked against the fixture's own account of what happened to it. Nothing of the person's is read
or changed: the app keeps nothing in this mode, only the fixture window is worked, and an app the person never
answered for is refused before anything of it is read.

Files pass through a folder of the check's own (``--files``): a file the agent puts there comes marked as from
the internet, a copy of it goes back, and a key file is never taken. The live view (``--live``) sends pictures of
the worked fixture window; a stand-in for the agent's model describes them on the deck, and the privacy gate's "off"
goes back to the app. Handing web pages to Captain for Chrome comes in a later phase.

    dotnet build captain-for-windows/CaptainForWindows.sln
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\channel_check.py [path to CaptainForWindows.exe]

Exit code 0 when every check passes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE_DEFAULT = ROOT / "captain-for-windows/src/CaptainForWindows/bin/Debug/net10.0-windows10.0.22621.0/CaptainForWindows.exe"

# Nothing of the person's deck: its data, its keys and Captain's home are this check's own.
TMP = Path(tempfile.mkdtemp(prefix="captain-w2-channel-"))
FILES = TMP / "files"            # the PC's folder for files in this check
for var in ("HOME", "USERPROFILE"):
    os.environ[var] = str(TMP / "home")
(TMP / "home").mkdir()
os.environ["FD_DATA_DIR"] = str(TMP / "fd-data")
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

from captain_claw import insights  # noqa: E402
from captain_claw.flight_deck import agent_identity, agent_names, mac_stream, speaker_grants  # noqa: E402
from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
from captain_claw.flight_deck import browser_clip as bc  # noqa: E402
from captain_claw.flight_deck import browser_hands as bh  # noqa: E402
from captain_claw.flight_deck import mac_hands as mh  # noqa: E402
from captain_claw.flight_deck.agent_identity import AgentCaller  # noqa: E402
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db  # noqa: E402
from captain_claw.flight_deck.db import FlightDeckDB  # noqa: E402
from captain_claw.tools import mac as mac_tool  # noqa: E402

CHECKS: list[dict] = []


def check(name: str, ok: bool, note: str = "", ms: int | None = None) -> bool:
    row = {"check": name, "ok": bool(ok)}
    if note:
        row["note"] = note
    if ms is not None:
        row["ms"] = ms
    CHECKS.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return bool(ok)


def jpeg_size(data: bytes) -> tuple[int, int]:
    """A JPEG's width and height, from its frame header; (0, 0) when it isn't one."""
    if data[:2] != b"\xff\xd8":
        return 0, 0
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return 0, 0
        marker, size = data[i + 1], int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + size
    return 0, 0


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class App:
    """Captain for Windows in its --hands-link mode, with its lines of JSON read as they come."""

    def __init__(self, binary: str, deck: str, token: str, answers: str, live: str = ""):
        self.binary, self.deck, self.token, self.answers, self.live = binary, deck, token, answers, live
        self.proc: asyncio.subprocess.Process | None = None
        self.events: list[dict] = []
        self.reader: asyncio.Task | None = None

    async def start(self) -> None:
        # No remote connection, whatever is open on the PC the check runs on (away_check.py checks one).
        env = {**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": self.token, "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1",
               "CAPTAIN_FOR_WINDOWS_HOME": str(TMP / "app-home"), "CAPTAIN_FOR_WINDOWS_REMOTE": "0"}
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "-deckURL", self.deck, "--answers", self.answers, "--files", str(FILES),
            *(["--live", self.live] if self.live else []),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=env)
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        assert self.proc and self.proc.stdout
        while True:
            raw = await self.proc.stdout.readline()
            if not raw:
                return
            try:
                self.events.append(json.loads(raw))
            except ValueError:
                pass

    def last(self, event: str = "state") -> dict:
        return next((e for e in reversed(self.events) if e.get("event") == event), {})

    async def say(self, word: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((word + "\n").encode())
        await self.proc.stdin.drain()

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await self.say("quit")
                await asyncio.wait_for(self.proc.wait(), 8)
            except Exception:
                self.proc.kill()
        if self.reader:
            self.reader.cancel()


async def until(what, seconds: float = 12.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        await asyncio.sleep(0.05)
    return False


async def main(binary: str) -> int:
    db = FlightDeckDB(TMP / "fd.db")
    await db.init()
    prev = fd_auth._db
    set_auth_db(db)
    os.environ["FD_AUTH_ENABLED"] = "true"
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES ('person', 'person@example.test', 'x', 'The Person', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()

    # Which agent is calling: X-Agent-Auth "<owner>:<slug>" (on a real deck its own records say).
    def caller(request, *, what):
        if agent_identity.is_browser_request(request):
            raise HTTPException(403, "not for browsers")
        owner, _, slug = request.headers.get("X-Agent-Auth", "").partition(":")
        if not slug:
            raise HTTPException(403, "Unknown agent")
        return AgentCaller(slug=slug, owner=owner)

    agent_identity.require_agent_caller = caller

    async def name(slug, viewer_id=""):
        return {"scout": "Scout", "ledger": "Ledger"}.get(slug, slug)

    agent_names.display_name = name

    app = FastAPI()
    app.add_middleware(speaker_grants.GrantGuardMiddleware)
    for router in (bc.router, bc.owner_router, bh.router, mh.router, mh.agent_router, mh.owner_router):
        app.include_router(router)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    serving = asyncio.create_task(server.serve())
    await until(lambda: server.started, 5)
    base = f"http://127.0.0.1:{port}"
    client = httpx.AsyncClient(base_url=base, timeout=70)
    agent = {"X-Agent-Auth": "person:scout"}
    person = {"Authorization": f"Bearer {create_access_token('person')}"}
    token = new_pat()
    await db.create_pat("person", hash_token(token), "Desktop · Check PC")

    async def act(action: str, args: dict | None = None, *, slug: str = "scout", wait: float = 20, **more) -> dict:
        t0 = time.monotonic()
        r = await client.post("/fd/mac-hands/agent/act", headers={"X-Agent-Auth": f"person:{slug}"},
                              json={"action": action, "args": args or {}, "wait": wait, **more})
        out = r.json() if r.status_code == 200 else {"ok": False, "code": f"http_{r.status_code}", "error": r.text}
        out["_ms"] = int((time.monotonic() - t0) * 1000)
        return out

    # The stand-in's answers, in the order the questions come: Explorer (no answer), Send (no), Send (yes).
    # Live view on, a picture every half second while an agent works the fixture (W4). The deck's describer stands in
    # for the agent's model: no model is up in this check, and the privacy gate is the check's to say.
    frames: list[bytes] = []
    gate = {"on": False}

    async def stand_in(owner, slug, data, mime):
        frames.append(data)
        return f"A window with a button “Press me” and a field “Name”. #{len(frames)}", 30

    async def gated(owner):
        return gate["on"]

    mac_stream._describe, mac_stream._gated = stand_in, gated
    pc = App(binary, base, token, "none,no,yes", live="0.5")
    try:
        await pc.start()
        if not await until(lambda: pc.last("started") or pc.last("error"), 25) or pc.last("error"):
            check("the app started against the deck", False, (pc.last("error") or {}).get("say", "it printed nothing"))
            return report()
        started = pc.last("started")
        fx, state_path = started["fixture"], Path(started["state"])

        def state() -> dict:
            for _ in range(5):
                try:
                    return json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    time.sleep(0.02)
            return {}

        connected = await until(lambda: bool(mh.connections("person")), 20)
        check("the PC connects with its own token and lends its hands", connected, pc.last().get("link", ""))
        if not connected:
            return report()
        conn = mh.connections("person")[0]
        check("the deck knows it is a Windows PC, and its name", getattr(conn, "os", "") == "windows" and bool(getattr(conn, "mac", "")),
              f"os={getattr(conn, 'os', None)!r}")
        status = (await client.get("/fd/mac-hands/agent/status", headers=agent)).json()
        check("the agent's status says a computer is there", status.get("connected") and len(status.get("macs", [])) == 1, json.dumps(status)[:300])
        check("the app says who it is connected as", await until(lambda: "The Person" in pc.last().get("link", ""), 5),
              pc.last().get("link", ""))
        await until(lambda: bool(state()), 10)

        locked = bool(status.get("macs", [{}])[0].get("locked"))
        n = int(state().get("button") or 0)
        if locked:
            refused = await act("press", {"app": fx, "find": "Press me"})
            check("the screen is locked: the PC says so, and nothing on it is read or worked",
                  refused.get("code") == "locked" and int(state().get("button") or 0) == n, refused.get("error", ""), refused["_ms"])
            check("the checks that work a window were skipped: the screen is locked", True, "skipped")
        else:
            # Looking and acting, through the deck.
            looked = await act("look", {"app": fx})
            check("look: the window comes back as an outline", looked.get("ok") and "Press me" in looked.get("content", ""),
                  looked.get("error", "") or looked.get("content", "")[:600], looked["_ms"])
            check("…and the deck's answer says it came from a Windows PC", looked.get("os") == "windows" and bool(looked.get("mac")),
                  json.dumps({k: looked.get(k) for k in ("os", "mac")}))
            # The agent's own tool: its first answer from the PC says which machine it is, and its keys (D2).
            mac_tool._fd = lambda: (base, dict(agent))
            run = {"_agent": types.SimpleNamespace(_turn_source=("web", "Flight Deck")),
                   "_runtime_base_path": str(TMP / "agent"), "_session_id": "check"}
            told = await mac_tool.MacTool().execute(action="look", app=fx, full=True, **run)
            again = await mac_tool.MacTool().execute(action="look", app=fx, full=True, **run)
            check("…and the tool's first answer from the PC says it is a Windows PC, with ctrl for cmd, once a run",
                  told.success and "Windows PC" in told.content and "ctrl+c" in told.content
                  and again.success and "Windows PC" not in again.content, (told.content or told.error or "")[-400:])
            # D3: a computer named by the agent; a name that fits none is refused with the names there are.
            named = await act("look", {"app": fx}, on=str(looked.get("mac") or "")[:80])
            wrong = await act("look", {"app": fx}, on="Kitchen")
            check("an agent may name the PC; a name that fits no computer is refused with the PC's name",
                  named.get("ok") and wrong.get("code") == "no_such_machine" and str(looked.get("mac")) in wrong.get("error", ""),
                  wrong.get("error", "")[:200])
            n = int(state().get("button") or 0)
            pressed = await act("press", {"app": fx, "find": "Press me"})
            check("press: the fixture's own count goes up", pressed.get("ok") and int(state().get("button") or 0) == n + 1,
                  pressed.get("error", ""), pressed["_ms"])
            found = await act("find", {"app": fx, "text": "Send"})
            check("find: answers with what it found", found.get("ok") and "Send" in found.get("content", ""), found.get("error", ""),
                  found["_ms"])
            typed_text = "quarterly numbers 4711"
            typed = await act("set_text", {"app": fx, "find": "Name", "kind": "text field", "text": typed_text})
            check("text reaches the field", typed.get("ok") and state().get("field") == typed_text, typed.get("error", ""), typed["_ms"])
            batch = await act("batch", {"app": fx, "steps": [{"action": "press", "find": "Press me"},
                                                               {"action": "press", "find": "Press me"}]})
            check("a batch of two presses is one round", batch.get("ok") and int(state().get("button") or 0) == n + 3,
                  batch.get("error", ""), batch["_ms"])
            # A picture of the window (W3): it travels in the answer, and nothing of it is written on the PC.
            shot = await act("shot", {"app": fx})
            check("a picture of the window comes back in the answer", shot.get("ok") is True
                  and len(shot.get("image") or "") > 1000 and shot.get("image_type") == "image/jpeg",
                  (shot.get("error") or shot.get("content") or "")[:200])

            # Live view (W4): while the agent works the fixture window, pictures of it go to the deck, are described
            # there, and the agent reads them as words.
            check("live view: the deck said in its welcome that it takes pictures", pc.last().get("deck_live") is True,
                  json.dumps({k: pc.last().get(k) for k in ("deck_live", "live")}))
            await act("look", {"app": fx})
            came = await until(lambda: len(frames) >= 2, 15)
            seen = (await client.post("/fd/mac-hands/agent/live", headers=agent, json={"watch": 0})).json()
            sizes = [jpeg_size(f) for f in frames]
            check("live view: pictures of the worked window reach the deck, and the agent reads them as words",
                  came and seen.get("ok") is True and "Press me" in seen.get("content", "")
                  and "Captain hands fixture" in seen.get("content", "") and "about every 0.5 s" in seen.get("content", ""),
                  (seen.get("content") or seen.get("error") or "")[:300])
            check("live view: each a JPEG of at most 960 a side", bool(sizes) and all(0 < max(wh) <= 960 for wh in sizes),
                  str(sizes[:4]))
            said = await until(lambda: "Sending:" in pc.last().get("live", "") and "described in about" in pc.last().get("live", ""), 8)
            check("live view: the app says what it is sending", said, pc.last().get("live", ""))
            # The privacy gate: the deck says off, the app stops for the run and says why.
            gate["on"] = True
            kept = mac_stream._LIVE.get(("person", "scout"))
            if kept is not None:
                kept.gate_at = 0.0                 # the gate's answer is asked again with the next picture
            off = await until(lambda: "privacy gate" in pc.last().get("live", ""), 10)
            before = len(frames)
            await asyncio.sleep(1.5)
            told_off = (await client.post("/fd/mac-hands/agent/live", headers=agent, json={"watch": 0})).json()
            check("live view: with the privacy gate on, the deck says off, the app stops sending and says so",
                  off and len(frames) == before and told_off.get("code") == "no_live" and "privacy gate" in told_off.get("error", ""),
                  pc.last().get("live", "") + " | " + told_off.get("error", "")[:160])

            # The person's rules hold through the channel.
            asked = len(pc.last().get("asked", []))
            never = await act("open", {"app": "Settings"})
            check("an app on the never list is refused, not started, and nobody is asked", never.get("code") == "never"
                  and len(pc.last().get("asked", [])) == asked, never.get("error", "") or never.get("content", "")[:200])
            unanswered = await act("look", {"app": "explorer"})
            await until(lambda: len(pc.last().get("asked", [])) == asked + 1, 3)
            check("an app the person hasn't answered for: asked at the PC, and with no answer nothing is read",
                  unanswered.get("code") == "no_answer" and len(pc.last().get("asked", [])) == asked + 1
                  and "Scout" in pc.last()["asked"][-1], unanswered.get("error") or unanswered.get("content", "")[:80])
            sent = int(state().get("sent") or 0)
            no = await act("press", {"app": fx, "find": "Send", "kind": "button"})
            check("“Send” needs a yes: the person says no, nothing is sent", no.get("code") == "refused"
                  and int(state().get("sent") or 0) == sent, no.get("error", ""))
            alone = await act("batch", {"app": fx, "steps": [{"action": "press", "find": "Press me"},
                                                               {"action": "press", "find": "Send", "kind": "button"}]})
            check("the same inside a batch: refused, nobody asked", not alone.get("ok") and int(state().get("sent") or 0) == sent
                  and len(pc.last().get("asked", [])) == asked + 2, alone.get("error", "")[:160])
            yes = await act("press", {"app": fx, "find": "Send", "kind": "button"})
            check("with a yes it is sent, once", yes.get("ok") and int(state().get("sent") or 0) == sent + 1, yes.get("error", ""))
            nothing = await act("allow", {"app": "explorer"})
            check("nothing the deck sends can allow an app", nothing.get("code") == "bad_request", json.dumps(nothing)[:200])
            # What the person's pages get.
            seen = (await client.get("/fd/mac-hands/activity", headers=person)).json()
            text = json.dumps(seen, ensure_ascii=False)
            check("the person's pages see what was done, in plain words",
                  seen.get("state") == "connected" and any(r.get("says", "").startswith("Pressed") for r in seen.get("recent", []))
                  and any(r.get("code") == "refused" for r in seen.get("recent", [])), text[:400])
            check("what was typed is nowhere in it, nor in the PC's own record",
                  typed_text not in text and typed_text not in json.dumps(pc.last().get("record", []), ensure_ascii=False))

        # Files (W3): the PC said so in its hello, so they go to it, through its own folder.
        r = await client.post("/fd/mac-hands/agent/act", headers=agent,
                              json={"action": "put_file", "args": {}, "wait": 10,
                                    "file": {"name": "../notes:1.txt", "data": "aGVsbG8="}})
        put = r.json() if r.status_code == 200 else {"ok": False, "error": r.text[:200]}
        saved = FILES / "notes1.txt"
        mark = ""
        try:
            mark = Path(str(saved) + ":Zone.Identifier").read_text(encoding="utf-8")
        except OSError:
            pass
        check("put_file: saved in the PC's folder for files, under a safe name, marked as from the internet",
              put.get("ok") is True and saved.is_file() and saved.read_bytes() == b"hello" and "ZoneId=3" in mark
              and "Mac" not in put.get("content", ""), json.dumps(put)[:300])
        asked = len(pc.last().get("asked", []))
        got = await act("get_file", {"path": "notes1.txt"})
        check("get_file: a copy of what is in that folder, without a question",
              got.get("ok") is True and got.get("file") == "aGVsbG8=" and got.get("file_name") == "notes1.txt"
              and len(pc.last().get("asked", [])) == asked, json.dumps({k: v for k, v in got.items() if k != "file"})[:300])
        key = await act("get_file", {"path": str(TMP / ".ssh" / "id_ed25519")})
        check("get_file: a key file is never taken, whatever is asked", key.get("ok") is False and key.get("code") == "never",
              json.dumps(key)[:300])
        acts = (await client.get("/fd/mac-hands/activity", headers=person)).json().get("recent", [])
        check("the person's pages speak of the PC for files",
              any(row.get("did") == "Saved a file on the PC" for row in acts)
              and any(row.get("did") == "Took a copy of a file from the PC" for row in acts), json.dumps(acts)[:300])
        away = await act("look", {"app": fx}, origin="telegram")
        check("a task that didn't start at the PC: refused in the PC's words", away.get("ok") is False and "Windows" in away.get("error", "")
              and "Mac" not in away.get("error", ""), away.get("error", "")[:200])

        # Someone else's turn.
        ref = "process:scout:0123456789abcdef"
        speaker_grants.mint(agent_ref=ref, owner="person", speaker="member", lane="l", turn="t", conn_id="c")
        n = int(state().get("button") or 0)
        other = await act("press", {"app": fx, "find": "Press me"})
        check("while the agent answers someone else it doesn't reach the PC", other.get("code") == "others_turn"
              and int(state().get("button") or 0) == n)
        speaker_grants.end_turn(ref, "member", "l", "t")
        # Stop, from the deck; only the PC lets it again.
        stop = (await client.post("/fd/mac-hands/stop", headers=person, json={"agent": "scout"})).json()
        stopped_there = await until(lambda: "scout" in pc.last().get("stopped", []), 5)
        check("Stop from the deck reaches the PC", stop.get("macs") == 1 and stopped_there, json.dumps(stop))
        held = await act("press", {"app": fx, "find": "Press me"})
        check("stopped: nothing is done", held.get("code") == "stopped" and int(state().get("button") or 0) == n, held.get("error", ""))
        other_agent = await act("press", {"app": fx, "find": "Press me"}, slug="ledger")
        if locked:
            check("the person's other agent isn't stopped (it gets the PC's own answer)", other_agent.get("code") == "locked",
                  other_agent.get("error", ""))
        else:
            check("the person's other agent still works", other_agent.get("ok") and int(state().get("button") or 0) == n + 1,
                  other_agent.get("error", ""))
        await pc.say("let")
        await until(lambda: not mh.connections("person")[0].stopped, 5)
        again = await act("press", {"app": fx, "find": "Press me"})
        if locked:
            check("let again at the PC: it is no longer stopped", again.get("code") == "locked", again.get("error", ""))
        else:
            check("let again at the PC: it works", again.get("ok") and int(state().get("button") or 0) == n + 2, again.get("error", ""))
        over = (await client.post("/fd/mac-hands/agent/turn-over", headers=agent)).json()
        check("the run being over reaches the PC", over == {"ok": True, "macs": 1}, json.dumps(over))
        # The connection.
        conn = mh.connections("person")[0]
        await conn.ws.close(code=1012)
        t0 = time.monotonic()
        back = await until(lambda: any(c is not conn for c in mh.connections("person")), 20)
        check("a dropped connection comes back by itself", back, f"after {time.monotonic() - t0:.1f} s")
        if back:
            again = await act("press", {"app": fx, "find": "Press me"})
            check("and requests reach it again", again.get("ok") or (locked and again.get("code") == "locked"), again.get("error", ""))
        await pc.say("off")
        gone = await until(lambda: not mh.connections("person"), 8)
        off = await act("look", {"app": fx})
        check("the switch off at the PC: the PC is gone from the deck", gone and off.get("code") == "no_mac", off.get("error", "")[:120])
        await pc.say("on")
        back_on = await until(lambda: bool(mh.connections("person")), 15)
        after = await act("look", {"app": fx})
        check("the switch on again: it is back", back_on and (after.get("ok") or (locked and after.get("code") == "locked")),
              after.get("error", ""))
        listed = (await client.get("/fd/browsers", headers=person)).json()["browsers"]
        await client.delete(f"/fd/browsers/{next(r['id'] for r in listed if r.get('kind') == 'desktop')}", headers=person)
        cut = await until(lambda: not mh.connections("person"), 8)
        await asyncio.sleep(5)
        check("the PC removed on the deck: cut off, and it doesn't come back", cut and not mh.connections("person")
              and (await act("look", {"app": fx})).get("code") == "no_mac", pc.last().get("link", ""))
        return report()
    finally:
        await pc.stop()
        await client.aclose()
        server.should_exit = True
        await serving
        await db.close()
        # The mac tool, run here in-process, opened its insights to read what was learned: an open
        # connection's thread would keep this check from ever exiting.
        for mgr in (insights._manager, *insights._session_managers.values()):
            if mgr is not None:
                await mgr.close()
        set_auth_db(prev)
        shutil.rmtree(TMP, ignore_errors=True)


def report() -> int:
    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed}, ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else str(EXE_DEFAULT))))
