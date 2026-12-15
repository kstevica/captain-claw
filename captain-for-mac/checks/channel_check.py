"""The channel between Flight Deck and Captain for Mac, end to end (hands plan H3).

Starts the deck's own routes for the Mac (``mac_hands.py``) on a spare port
with a database of its own, starts a debug build of the app against it
(``--hands-link``: the real channel and the real gate, working the app's own
fixture window, with a stand-in answering the questions), and asks things of
the Mac the way an agent does — through ``/fd/mac-hands/agent/act``.

Each answer is checked against the fixture's own account of what happened to
it. Nothing of the person's is read or changed: the app keeps nothing in this
mode, and only the fixture window is worked.

    swift build
    <repo>/.venv/bin/python captain-for-mac/checks/channel_check.py [path to the debug binary]

Needs Accessibility allowed for the binary. Exit code 0 when every check passes.
"""

from __future__ import annotations

import asyncio
import json
import re
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

from captain_claw.flight_deck import agent_identity, agent_names, speaker_grants  # noqa: E402
from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
from captain_claw.flight_deck import browser_clip as bc  # noqa: E402
from captain_claw.flight_deck import mac_hands as mh  # noqa: E402
from captain_claw.flight_deck.agent_identity import AgentCaller  # noqa: E402
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db  # noqa: E402
from captain_claw.flight_deck.db import FlightDeckDB  # noqa: E402

CHECKS: list[dict] = []


def check(name: str, ok: bool, note: str = "", ms: int | None = None) -> bool:
    row = {"check": name, "ok": bool(ok)}
    if note:
        row["note"] = note
    if ms is not None:
        row["ms"] = ms
    CHECKS.append(row)
    return bool(ok)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class App:
    """The debug build, with its lines of JSON read as they come."""

    def __init__(self, binary: str, deck: str, token: str, answers: str):
        self.binary, self.deck, self.token, self.answers = binary, deck, token, answers
        self.proc: asyncio.subprocess.Process | None = None
        self.events: list[dict] = []
        self.reader: asyncio.Task | None = None

    async def start(self) -> None:
        env = {**os.environ, "CAPTAIN_FOR_MAC_TOKEN": self.token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"}
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "-deckURL", self.deck, "--answers", self.answers,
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
                await asyncio.wait_for(self.proc.wait(), 5)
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
    tmp = Path(tempfile.mkdtemp(prefix="captain-channel-"))
    db = FlightDeckDB(tmp / "fd.db")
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
    for router in (bc.router, bc.owner_router, mh.router, mh.agent_router, mh.owner_router):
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
    await db.create_pat("person", hash_token(token), "Desktop · Check Mac")

    async def act(action: str, args: dict | None = None, *, slug: str = "scout", wait: float = 20) -> dict:
        t0 = time.monotonic()
        r = await client.post("/fd/mac-hands/agent/act", headers={"X-Agent-Auth": f"person:{slug}"},
                              json={"action": action, "args": args or {}, "wait": wait})
        out = r.json() if r.status_code == 200 else {"ok": False, "code": f"http_{r.status_code}", "error": r.text}
        out["_ms"] = int((time.monotonic() - t0) * 1000)
        return out

    # The stand-in's answers, in the order the questions come: Finder (no answer), Send (no), Send (yes).
    mac = App(binary, base, token, "none,no,yes")
    try:
        await mac.start()
        if not await until(lambda: mac.last("started") or mac.last("error"), 15) or mac.last("error"):
            check("the app started against the deck", False, (mac.last("error") or {}).get("say", "it printed nothing"))
            return report()
        started = mac.last("started")
        fx, state_path = started["fixture"], Path(started["state"])

        def state() -> dict:
            try:
                return json.loads(state_path.read_text())
            except (OSError, ValueError):
                return {}

        connected = await until(lambda: bool(mh.connections("person")), 15)
        check("the Mac connects with its own token and lends its hands", connected, mac.last().get("link", ""))
        if not connected:
            return report()
        status = (await client.get("/fd/mac-hands/agent/status", headers=agent)).json()
        check("the agent's status says a Mac is there", status.get("connected") and len(status.get("macs", [])) == 1)
        check("the app says who it is connected as", await until(lambda: "The Person" in mac.last().get("link", ""), 5),
              mac.last().get("link", ""))
        await until(lambda: bool(state()), 10)

        # A locked Mac shows its windows to nobody: it says so, and the checks that work a window wait.
        locked = bool(status.get("macs", [{}])[0].get("locked"))
        n = int(state().get("button") or 0)
        if locked:
            refused = await act("press", {"app": fx, "find": "Press me"})
            check("the screen is locked: the Mac says so, and nothing on it is read or worked",
                  refused.get("code") == "locked" and int(state().get("button") or 0) == n, refused.get("error", ""), refused["_ms"])
            seen = (await client.get("/fd/mac-hands/activity", headers=person)).json()
            check("the person's pages show the Mac as locked, and the refusal",
                  seen["macs"][0].get("locked") is True and any(r.get("code") == "locked" for r in seen.get("recent", [])))
            check("the checks that work a window were skipped: the screen is locked", True, "skipped")
            nothing = await act("allow", {"app": "Finder"})
            check("nothing the deck sends can allow an app", nothing.get("code") == "bad_request")
        else:
            # Looking and acting, through the deck.
            looked = await act("look", {"app": fx})
            check("look: the window comes back as an outline", looked.get("ok") and "Press me" in looked.get("content", ""),
                  looked.get("error", "") or looked.get("content", "")[:600], looked["_ms"])
            n = int(state().get("button") or 0)
            pressed = await act("press", {"app": fx, "find": "Press me"})
            check("press: the fixture's own count goes up", pressed.get("ok") and int(state().get("button") or 0) == n + 1,
                  pressed.get("error", ""), pressed["_ms"])
            found = await act("find", {"app": fx, "text": "Send"})
            check("find: answers with what it found", found.get("ok") and "Send" in found.get("content", ""), found.get("error", ""),
                  found["_ms"])
            typed_text = "quarterly numbers 4711"
            typed = await act("set_text", {"app": fx, "find": "Name", "kind": "text field", "text": typed_text})
            check("typing reaches the field", typed.get("ok") and state().get("field") == typed_text, typed.get("error", ""), typed["_ms"])
            batch = await act("batch", {"app": fx, "steps": [{"action": "press", "find": "Press me"},
                                                               {"action": "press", "find": "Press me"}]})
            check("a batch of two presses is one round", batch.get("ok") and int(state().get("button") or 0) == n + 3,
                  batch.get("error", ""), batch["_ms"])
            shot = await act("shot", {"app": fx, "path": "/tmp/should-not-be-written.png"})
            if shot.get("code") == "no_permission":
                check("a picture: skipped, Screen Recording isn't allowed for this binary", True, "skipped")
            else:
                check("a picture of the window travels in the answer; no file is written on the Mac",
                      shot.get("ok") and len(shot.get("image", "")) > 1000 and not Path("/tmp/should-not-be-written.png").exists()
                      and "path" not in (shot.get("data") or {}), shot.get("error", ""), shot["_ms"])

            # A window that shares none of what it shows: its text is read off a picture on the Mac,
            # and what was read is pressed by its ref (hands plan H5).
            if shot.get("code") != "no_permission":
                await act("menu", {"app": fx, "path": "Fixture > Canvas"})
                await until(lambda: bool(state().get("canvasOpen")), 5)
                await asyncio.sleep(0.6)
                seen = await act("see", {"app": fx, "window": "Captain canvas"}, wait=50)
                ref = re.search(r"\[(t\d+)\] “Refill”", seen.get("content", ""))
                check("the text of a window that shares nothing is read off a picture, each piece with a ref",
                      seen.get("ok") and bool(ref) and "image" not in seen, seen.get("error", ""), seen["_ms"])
                n = int(state().get("canvasRefill") or 0)
                clicked = await act("press", {"ref": ref.group(1) if ref else "t0"})
                await until(lambda: int(state().get("canvasRefill") or 0) == n + 1, 3)
                check("a press on what was read clicks it, and the answer says what changed in the picture",
                      clicked.get("ok") and int(state().get("canvasRefill") or 0) == n + 1 and "“Count: 1”" in clicked.get("content", ""),
                      clicked.get("error", ""), clicked["_ms"])
                await act("menu", {"app": fx, "path": "Fixture > Canvas"})

            # The person's rules hold through the channel.
            asked = len(mac.last().get("asked", []))
            never = await act("open", {"app": "System Settings"})
            check("an app on the never list is refused, and nobody is asked", never.get("code") == "never"
                  and len(mac.last().get("asked", [])) == asked, never.get("error", ""))
            unanswered = await act("look", {"app": "Finder"})
            await until(lambda: len(mac.last().get("asked", [])) == asked + 1, 3)
            check("an app the person hasn't answered for: asked at the Mac, and with no answer nothing is read",
                  unanswered.get("code") == "no_answer" and len(mac.last().get("asked", [])) == asked + 1
                  and "Scout" in mac.last()["asked"][-1], unanswered.get("error") or unanswered.get("content", "")[:80])
            sent = int(state().get("sent") or 0)
            no = await act("press", {"app": fx, "find": "Send"})
            check("“Send” needs a yes: the person says no, nothing is sent", no.get("code") == "refused"
                  and int(state().get("sent") or 0) == sent, no.get("error", ""))
            alone = await act("batch", {"app": fx, "steps": [{"action": "press", "find": "Press me"}, {"action": "press", "find": "Send"}]})
            check("the same inside a batch: refused, nobody asked", not alone.get("ok") and int(state().get("sent") or 0) == sent
                  and len(mac.last().get("asked", [])) == asked + 2, alone.get("error", "")[:120])
            yes = await act("press", {"app": fx, "find": "Send"})
            check("with a yes it is sent, once", yes.get("ok") and int(state().get("sent") or 0) == sent + 1, yes.get("error", ""))
            nothing = await act("allow", {"app": "Finder"})
            check("nothing the deck sends can allow an app", nothing.get("code") == "bad_request")

            # What the person's pages get.
            seen = (await client.get("/fd/mac-hands/activity", headers=person)).json()
            text = json.dumps(seen, ensure_ascii=False)
            check("the person's pages see what was done, in plain words",
                  seen.get("state") == "connected" and any(r.get("says", "").startswith("Pressed") for r in seen.get("recent", []))
                  and any(r.get("code") == "refused" for r in seen.get("recent", [])))
            check("what was typed is nowhere in it, nor in the Mac's own record",
                  typed_text not in text and typed_text not in json.dumps(mac.last().get("record", []), ensure_ascii=False))

        # Someone else's turn.
        ref = "process:scout:0123456789abcdef"
        speaker_grants.mint(agent_ref=ref, owner="person", speaker="member", lane="l", turn="t", conn_id="c")
        n = int(state().get("button") or 0)
        other = await act("press", {"app": fx, "find": "Press me"})
        check("while the agent answers someone else it doesn't reach the Mac", other.get("code") == "others_turn"
              and int(state().get("button") or 0) == n)
        speaker_grants.end_turn(ref, "member", "l", "t")

        # Stop, from the deck; only the Mac lets it again.
        stop = (await client.post("/fd/mac-hands/stop", headers=person, json={"agent": "scout"})).json()
        stopped_there = await until(lambda: "scout" in mac.last().get("stopped", []), 5)
        check("Stop from the deck reaches the Mac", stop.get("macs") == 1 and stopped_there)
        held = await act("press", {"app": fx, "find": "Press me"})
        check("stopped: nothing is done", held.get("code") == "stopped" and int(state().get("button") or 0) == n, held.get("error", ""))
        other_agent = await act("press", {"app": fx, "find": "Press me"}, slug="ledger")
        if locked:
            check("the person's other agent isn't stopped (it gets the Mac's own answer)", other_agent.get("code") == "locked",
                  other_agent.get("error", ""))
        else:
            check("the person's other agent still works", other_agent.get("ok") and int(state().get("button") or 0) == n + 1,
                  other_agent.get("error", ""))
        await mac.say("let")
        await until(lambda: not mh.connections("person")[0].stopped, 5)
        again = await act("press", {"app": fx, "find": "Press me"})
        if locked:
            check("let again at the Mac: it is no longer stopped", again.get("code") == "locked", again.get("error", ""))
        else:
            check("let again at the Mac: it works", again.get("ok") and int(state().get("button") or 0) == n + 2, again.get("error", ""))
        over = (await client.post("/fd/mac-hands/agent/turn-over", headers=agent)).json()
        check("the run being over reaches the Mac", over == {"ok": True, "macs": 1})

        # The connection.
        conn = mh.connections("person")[0]
        await conn.ws.close(code=1012)
        t0 = time.monotonic()
        back = await until(lambda: any(c is not conn for c in mh.connections("person")), 20)
        check("a dropped connection comes back by itself", back, f"after {time.monotonic() - t0:.1f} s")
        if back:
            again = await act("press", {"app": fx, "find": "Press me"})
            check("and requests reach it again", again.get("ok") or (locked and again.get("code") == "locked"), again.get("error", ""))
        await mac.say("off")
        gone = await until(lambda: not mh.connections("person"), 8)
        off = await act("look", {"app": fx})
        check("the switch off at the Mac: the Mac is gone from the deck", gone and off.get("code") == "no_mac", off.get("error", "")[:80])
        await mac.say("on")
        back_on = await until(lambda: bool(mh.connections("person")), 15)
        after = await act("look", {"app": fx})
        check("the switch on again: it is back", back_on and (after.get("ok") or (locked and after.get("code") == "locked")),
              after.get("error", ""))
        listed = (await client.get("/fd/browsers", headers=person)).json()["browsers"]
        await client.delete(f"/fd/browsers/{listed[0]['id']}", headers=person)
        cut = await until(lambda: not mh.connections("person"), 8)
        await asyncio.sleep(5)
        check("the Mac removed on the deck: cut off, and it doesn't come back", cut and not mh.connections("person")
              and (await act("look", {"app": fx})).get("code") == "no_mac", mac.last().get("link", ""))
        return report()
    finally:
        await mac.stop()
        await client.aclose()
        server.should_exit = True
        await serving
        await db.close()
        set_auth_db(prev)


def report() -> int:
    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed, "checks": CHECKS},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    default = ROOT / "captain-for-mac" / ".build" / "debug" / "CaptainForMac"
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else str(default))))
