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
import base64
import json
import shutil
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

from captain_claw.flight_deck import agent_identity, agent_names, mac_stream, speaker_grants  # noqa: E402
from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
from captain_claw.flight_deck import browser_clip as bc  # noqa: E402
from captain_claw.flight_deck import browser_hands as bh  # noqa: E402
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

    def __init__(self, binary: str, deck: str, token: str, answers: str, files: str):
        self.binary, self.deck, self.token, self.answers, self.files = binary, deck, token, answers, files
        self.proc: asyncio.subprocess.Process | None = None
        self.events: list[dict] = []
        self.reader: asyncio.Task | None = None

    async def start(self) -> None:
        env = {**os.environ, "CAPTAIN_FOR_MAC_TOKEN": self.token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"}
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "--as-browser", "-deckURL", self.deck, "--answers", self.answers,
            "--files", self.files, "--live", "0.5",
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


class Chrome:
    """A stand-in for Captain for Chrome on its own socket: says hello, and answers Flight Deck's
    question about a page from the Mac (``take_page``) as told — *has* says whether "its browser" shows it."""

    def __init__(self, url: str, token: str):
        self.url, self.token = url, token
        self.has = False
        self.acts: list[dict] = []
        self.ws = None
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        import websockets

        self.ws = await websockets.connect(self.url)
        await self.ws.send(json.dumps({"type": "hello", "token": self.token, "browser": "Chrome on macOS", "version": "0.14.0",
                                       "stopped": [], "hands": True}))
        await self.ws.recv()
        self.task = asyncio.create_task(self._serve())

    async def _serve(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "act":
                    continue
                self.acts.append(msg)
                if msg["action"] == "take_page":
                    out = ({"ok": True, "content": f"Opened in tab 7: Fixture — {msg['args']['url']}",
                            "data": {"here": True, "tab": 7, "opened": True}} if self.has else
                           {"ok": True, "content": "No tab of this browser shows that address.", "data": {"here": False}})
                elif msg["action"] == "read_page":
                    out = {"ok": True, "content": 'button "Web press" [ref_1]'}
                else:
                    out = {"ok": False, "error": "not something this stand-in does"}
                await self.ws.send(json.dumps({"type": "result", "id": msg["id"], **out}))
        except Exception:
            pass

    async def stop(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        if self.task:
            await asyncio.wait([self.task], timeout=2)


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
    await db.create_pat("person", hash_token(token), "Desktop · Check Mac")

    async def act(action: str, args: dict | None = None, *, slug: str = "scout", wait: float = 20,
                  browser_tool: bool = False) -> dict:
        t0 = time.monotonic()
        r = await client.post("/fd/mac-hands/agent/act", headers={"X-Agent-Auth": f"person:{slug}"},
                              json={"action": action, "args": args or {}, "wait": wait, "browser_tool": browser_tool})
        out = r.json() if r.status_code == 200 else {"ok": False, "code": f"http_{r.status_code}", "error": r.text}
        out["_ms"] = int((time.monotonic() - t0) * 1000)
        return out

    # The live view: the app sends pictures of the window being worked by itself (--live). A stand-in describes
    # them here, where the agent's own model would; no privacy gate in this deck.
    described: list[int] = []

    async def describe(owner: str, slug: str, data: bytes, mime: str) -> tuple[str, int]:
        described.append(len(data))
        return f"A window with a board, picture {len(described)}.", 0

    async def not_gated(owner: str) -> bool:
        return False

    mac_stream._describe = describe
    mac_stream._gated = not_gated

    # The stand-in's answers, in the order the questions come: Finder (no answer), Send (no), Send (yes).
    # The folder files pass through, and one outside it: both this check's own.
    files_dir = Path(tempfile.mkdtemp(prefix="captain-check-files-"))
    outside_dir = Path(tempfile.mkdtemp(prefix="captain-check-outside-"))
    mac = App(binary, base, token, "none,no,yes", str(files_dir))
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
                # The live view of that window: its pictures come by themselves, over the same channel.
                def view():
                    return mac_stream._LIVE.get(("person", "scout"))

                def of_canvas() -> bool:
                    return bool(view() and view().window == "Captain canvas" and any(not e.same for e in view().entries))

                came = await until(of_canvas, 10)
                r = await client.post("/fd/mac-hands/agent/live", headers=agent, json={"watch": 0})
                told = r.json() if r.status_code == 200 else {"error": r.text}
                check("live view: pictures of the window being worked reach the deck by themselves and are described",
                      came and bool(told.get("ok")) and "Live view of “Captain canvas”" in told.get("content", "")
                      and "A window with a board" in told.get("content", "") and max(described or [0]) > 1000,
                      told.get("error", "") or f"{len(described)} described")
                await asyncio.sleep(1.0)            # the press's own change has been pictured by now
                frames, calls = view().frames if view() else 0, len(described)
                await asyncio.sleep(2.0)
                check("…while nothing changes in the window, its pictures cost no description",
                      bool(view()) and view().frames >= frames + 2 and len(described) == calls,
                      f"{(view().frames if view() else 0) - frames} pictures, {len(described) - calls} described")
                clicked = await act("press", {"ref": ref.group(1) if ref else "t0"})
                again = await until(lambda: len(described) > calls, 6)
                check("…and what a step changes there is described again", bool(clicked.get("ok")) and again,
                      f"{len(described) - calls} described after the step")
                # Nobody reads: after a few the deck only holds the newest picture, and a read wakes the view.
                mac_stream.IDLE_AFTER = 2
                for _ in range(4):
                    await act("press", {"ref": ref.group(1) if ref else "t0"})
                    await asyncio.sleep(0.9)
                rested = await until(lambda: bool(view() and view().held is not None), 6)
                calls = len(described)
                await asyncio.sleep(1.5)
                check("…a view nobody reads rests: its newest picture is held, not described",
                      rested and len(described) == calls and view().idled > 0, f"{view().idled if view() else 0} held")
                r = await client.post("/fd/mac-hands/agent/live", headers=agent, json={"watch": 0})
                check("…and the agent's next read describes that picture and wakes the view",
                      r.status_code == 200 and bool(r.json().get("ok")) and len(described) == calls + 1 and view().held is None,
                      f"{len(described) - calls} described on the read")
                mac_stream.IDLE_AFTER = 5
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

            # Files, both ways, over the real link: one large enough to matter.
            payload = os.urandom(5 * 1024 * 1024)
            t0 = time.monotonic()
            r = await client.post("/fd/mac-hands/agent/act", headers=agent,
                                  json={"action": "put_file", "args": {}, "wait": 30,
                                        "file": {"name": "../big report.bin", "data": base64.b64encode(payload).decode()}})
            put = r.json() if r.status_code == 200 else {"ok": False, "error": r.text[:200]}
            saved = files_dir / "big report.bin"
            check("a 5 MB file of the agent's reaches the Mac whole, into the folder for files and nowhere else",
                  bool(put.get("ok")) and saved.is_file() and saved.read_bytes() == payload
                  and [p.name for p in files_dir.iterdir()] == ["big report.bin"] and not (files_dir.parent / "big report.bin").exists(),
                  put.get("error", ""), int((time.monotonic() - t0) * 1000))
            got = await act("get_file", {"path": "big report.bin"}, wait=30)
            check("and comes back whole, with nobody asked",
                  bool(got.get("ok")) and base64.b64decode(got.get("file") or "") == payload and got.get("file_name") == "big report.bin",
                  got.get("error", ""), got["_ms"])
            (outside_dir / "plan.txt").write_text("the plan")
            questions = len(mac.last().get("asked", []))
            held = await act("get_file", {"path": str(outside_dir / "plan.txt")})
            put_to_them = await until(lambda: len(mac.last().get("asked", [])) == questions + 1, 5)
            check("a file outside that folder: the person is asked, and with no answer nothing leaves",
                  held.get("ok") is False and held.get("code") == "no_answer" and not held.get("file") and put_to_them
                  and "plan.txt" in mac.last()["asked"][-1], held.get("code", "") + " " + held.get("error", "")[:80])
            never = await act("get_file", {"path": "~/.ssh/id_ed25519"})
            check("a key is never passed, and nobody is asked", never.get("code") == "never" and not never.get("file")
                  and len(mac.last().get("asked", [])) == questions + 1, never.get("error", "")[:80])
            listed = await act("get_file", {})
            check("with no path the folder's own list comes back", bool(listed.get("ok")) and "big report.bin" in listed.get("content", ""))

            # What the person's pages get.
            seen = (await client.get("/fd/mac-hands/activity", headers=person)).json()
            text = json.dumps(seen, ensure_ascii=False)
            check("the person's pages see what was done, in plain words",
                  seen.get("state") == "connected" and any(r.get("says", "").startswith("Pressed") for r in seen.get("recent", []))
                  and any(r.get("code") == "refused" for r in seen.get("recent", [])))
            check("what was typed is nowhere in it, nor in the Mac's own record",
                  typed_text not in text and typed_text not in json.dumps(mac.last().get("record", []), ensure_ascii=False))

        if not locked:
            # A web page in a browser window goes to Captain for Chrome (hands plan H7c). The test window
            # counts as a browser's here (--as-browser), and the page inside it has a web address.
            page = "http://fixture.invalid:8123/"
            chrome_token = new_pat()
            await db.create_pat("person", hash_token(chrome_token), "Browser · Check Chrome")
            chrome = Chrome(base.replace("http://", "ws://") + "/fd/clip/hands/ws", chrome_token)
            asked = len(mac.last().get("asked", []))
            noted = len((await client.get("/fd/mac-hands/activity", headers=person)).json().get("recent", []))
            n = int(state().get("button") or 0)
            await act("press", {"app": fx, "find": "Press me"}, browser_tool=True)
            check("no Captain for Chrome connected: the Mac works a browser window as before",
                  int(state().get("button") or 0) == n + 1)
            try:
                await chrome.start()
                await until(lambda: bh.lent_to("person", "scout"), 5)
                # Its browser doesn't show that address (another browser, another profile).
                there = await act("press", {"app": fx, "find": "Press me"}, browser_tool=True)
                check("a page Captain for Chrome's browser doesn't show: asked there once, then done on the Mac",
                      there.get("ok") and int(state().get("button") or 0) == n + 2
                      and [(a["action"], a["args"].get("url")) for a in chrome.acts] == [("take_page", page)], there.get("error", ""), there["_ms"])
                again = await act("press", {"app": fx, "find": "Press me"}, browser_tool=True)
                check("and for a while it isn't asked again", again.get("ok") and int(state().get("button") or 0) == n + 3
                      and len(chrome.acts) == 1, again.get("error", ""), again["_ms"])
                # Its browser shows it.
                mh._WEB_KEPT.clear()
                chrome.has = True
                looked = await act("look", {"app": fx}, browser_tool=True)
                check("a page it does show: not read on the Mac; the agent gets it in a tab of its own, with the page as the browser reads it",
                      looked.get("ok") and looked.get("handed") and looked.get("url") == page and looked.get("tab") == 7
                      and looked.get("content", "").startswith(f"That CaptainForMac window shows a web page: {page}")
                      and "Press me" not in looked.get("content", "") and 'button "Web press" [ref_1]' in looked.get("page", ""),
                      looked.get("error", "") or looked.get("content", "")[:300], looked["_ms"])
                pressed = await act("press", {"app": fx, "find": "Press me"}, browser_tool=True)
                check("and nothing in that window is pressed from the Mac", pressed.get("ok") is False and pressed.get("handed")
                      and int(state().get("button") or 0) == n + 3 and "Nothing was done on the Mac" in pressed.get("error", ""),
                      pressed.get("error", "")[:200], pressed["_ms"])
                batch = await act("batch", {"app": fx, "steps": [{"action": "press", "find": "Press me"},
                                                                   {"action": "press", "find": "Press me"}]}, browser_tool=True)
                check("nor by a batch", batch.get("ok") is False and batch.get("handed") and int(state().get("button") or 0) == n + 3,
                      batch.get("error", "")[:200], batch["_ms"])
                plain = await act("press", {"app": fx, "find": "Press me"})
                check("an agent without the browser tool has nowhere to go: the Mac works the window",
                      plain.get("ok") and int(state().get("button") or 0) == n + 4, plain.get("error", ""))
                rows = (await client.get("/fd/mac-hands/activity", headers=person)).json().get("recent", [])
                rows = rows[:len(rows) - noted]              # newest first: the ones since this part began
                check("handing a page over asks the person nothing, and the Mac's Activity holds only what the Mac did",
                      len(mac.last().get("asked", [])) == asked and len(rows) == 4
                      and all(r.get("ok") and r.get("says", "").startswith("Pressed") for r in rows),
                      " | ".join(str(r.get("says")) for r in rows))
            finally:
                await chrome.stop()
                await until(lambda: not bh.lent_to("person", "scout"), 5)
                mh._WEB_KEPT.clear()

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
        await client.delete(f"/fd/browsers/{next(r['id'] for r in listed if r.get('kind') == 'desktop')}", headers=person)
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
        shutil.rmtree(files_dir, ignore_errors=True)
        shutil.rmtree(outside_dir, ignore_errors=True)


def report() -> int:
    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed, "checks": CHECKS},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    default = ROOT / "captain-for-mac" / ".build" / "debug" / "CaptainForMac"
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else str(default))))
