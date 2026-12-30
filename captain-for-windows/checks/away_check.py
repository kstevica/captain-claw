"""Away mode, end to end, on Captain for Windows (W5; the Mac's ``captain-for-mac/checks/away_check.py``).

Starts the deck's own routes for the hands and for questions to a person on a spare port, with a database, data
folder and home of their own. Then starts the app against it (``--hands-link --away --nobody``: the real channel and
the real gate, working the app's own fixture window, away mode on, and nobody at the PC to click an answer), and asks
things of the PC the way an agent's turn from Telegram does. The person answers the way they would from a phone: in
Flight Deck's question dialog (``/fd/asks``).

Checked: the question reaches the person, and their answer reaches the PC; a "no" is a no; an answer that comes after
the agent stopped waiting is kept and used by the same step sent again, and by nothing else: another step that changes
something, or the end of the run, takes the question back; a click at the PC still counts and takes the question
back; with away mode off a turn from the phone gets nothing and no question leaves the PC; Flight Deck can turn away
mode off; an app is let in "only now" from away. And with away mode off, a PC used through a remote connection
(said by CAPTAIN_FOR_WINDOWS_REMOTE=1: its clicks don't answer the question there) sends the question to Flight Deck
all the same, and the answer from there counts. Every other run says no remote connection is open, whatever is open
on the PC the check runs on.

Nothing of the person's is read or changed: the app keeps nothing in this mode, never holds the display on, and only
the fixture window is worked. No real pointer or key is used.

    dotnet build captain-for-windows/CaptainForWindows.sln
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\away_check.py [path to CaptainForWindows.exe]

Needs an unlocked screen for the checks that work the window. Exit code 0 when every check passes.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE_DEFAULT = ROOT / "captain-for-windows/src/CaptainForWindows/bin/Debug/net10.0-windows10.0.22621.0/CaptainForWindows.exe"

# Nothing of the person's deck: its data, its keys and Captain's home are this check's own.
TMP = Path(tempfile.mkdtemp(prefix="captain-w5-away-"))
for var in ("HOME", "USERPROFILE"):
    os.environ[var] = str(TMP / "home")
(TMP / "home").mkdir()
os.environ["FD_DATA_DIR"] = str(TMP / "fd-data")
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

from captain_claw.flight_deck import (  # noqa: E402
    agent_identity,
    agent_names,
    ask_routes,
    mac_away,
    speaker_grants,
)
from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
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
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return bool(ok)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class App:
    """Captain for Windows in its --hands-link mode, with nobody at the PC, its lines of JSON read as they come."""

    def __init__(self, binary: str, deck: str, token: str, *flags: str, remote: bool = False):
        self.binary, self.deck, self.token, self.flags, self.remote = binary, deck, token, flags, remote
        self.proc: asyncio.subprocess.Process | None = None
        self.events: list[dict] = []
        self.reader: asyncio.Task | None = None

    async def start(self) -> None:
        env = {**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": self.token, "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1",
               "CAPTAIN_FOR_WINDOWS_HOME": str(TMP / "app-home"), "CAPTAIN_FOR_WINDOWS_REMOTE": "1" if self.remote else "0"}
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "--nobody", "-deckURL", self.deck, "--files", str(TMP / "files"), *self.flags,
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
                await asyncio.wait_for(self.proc.wait(), 10)
            except Exception:
                self.proc.kill()
        if self.reader:
            self.reader.cancel()


async def until(what, seconds: float = 12.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = what()
        if asyncio.iscoroutine(got):
            got = await got
        if got:
            return got
        await asyncio.sleep(0.05)
    return None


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

    def caller(request, *, what):
        owner, _, slug = request.headers.get("X-Agent-Auth", "").partition(":")
        if not slug:
            raise HTTPException(403, "Unknown agent")
        return AgentCaller(slug=slug, owner=owner)

    agent_identity.require_agent_caller = caller

    async def name(slug, viewer_id=""):
        return {"scout": "Scout"}.get(slug, slug)

    agent_names.display_name = name

    app = FastAPI()
    app.add_middleware(speaker_grants.GrantGuardMiddleware)
    for router in (mh.router, mh.agent_router, mh.owner_router, ask_routes.router):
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

    async def act(action: str, args: dict | None = None, *, origin: str = "telegram", wait: float = 20) -> dict:
        t0 = time.monotonic()
        r = await client.post("/fd/mac-hands/agent/act", headers=agent,
                              json={"action": action, "args": args or {}, "wait": wait, "origin": origin})
        out = r.json() if r.status_code == 200 else {"ok": False, "code": f"http_{r.status_code}", "error": r.text}
        out["_ms"] = int((time.monotonic() - t0) * 1000)
        return out

    async def asks() -> list[dict]:
        return (await client.get("/fd/asks", headers=person)).json()["asks"]

    async def empty() -> bool:
        return await asks() == []

    async def answer(ask: dict, words: str) -> int:
        return (await client.post(f"/fd/asks/{ask['id']}", headers=person, json={"answers": {"answer": words}})).status_code

    pc = App(binary, base, token, "--away")
    try:
        await pc.start()
        if not await until(lambda: pc.last("started") or pc.last("error"), 20) or pc.last("error"):
            check("the app started against the deck", False, (pc.last("error") or {}).get("say", "it printed nothing"))
            return report()
        started = pc.last("started")
        fx, state_path = started["fixture"], Path(started["state"])

        def state() -> dict:
            try:
                return json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}

        def sent() -> int:
            return int(state().get("sent") or 0)

        def record() -> list[str]:
            return pc.last().get("record", [])

        if not check("the PC connects and lends its hands", bool(await until(lambda: bool(mh.connections("person")), 15))):
            return report()
        conn = mh.connections("person")[0]
        status = (await client.get("/fd/mac-hands/agent/status", headers=agent)).json()
        check("the deck hears from the PC that away mode is on, and that it is a PC",
              bool(await until(lambda: mh.connections("person")[0].away, 5)) and conn.os == "windows"
              and (await client.get("/fd/mac-hands/agent/status", headers=agent)).json()["macs"][0].get("away") is True
              and bool(await until(lambda: pc.last().get("deck_away") is True, 5)), json.dumps(status)[:300])
        await until(lambda: bool(state()), 10)
        if status.get("macs", [{}])[0].get("locked"):
            check("the screen is locked: the checks that work a window were skipped", True, "unlock the PC and run it again")
            return report()

        # A turn from Telegram, away mode on.
        seen = await act("look", {"app": fx})
        check("a turn from Telegram reads the window while away mode is on", bool(seen.get("ok")) and "Send" in seen.get("content", ""),
              seen.get("error", ""), seen["_ms"])

        n = sent()
        going = asyncio.create_task(act("press", {"app": fx, "find": "Send"}))
        q = (await until(asks, 10) or [None])[0]
        check("“Send” needs a yes: with nobody at the PC the question reaches the person in Flight Deck",
              bool(q) and q["title"].startswith("Your PC") and "Send" in q["questions"][0]["question"]
              and q["questions"][0]["choices"] == ["Don't", "Allow this once", "Allow for the next 30 min", "Always allow"]
              and sent() == n, json.dumps(q, ensure_ascii=False)[:300] if q else "no question")
        if q:
            await answer(q, "Allow this once")
        out = await going
        check("their “Allow this once” from away lets that one step through", bool(out.get("ok")) and sent() == n + 1,
              out.get("error", ""), out["_ms"])
        check("the PC's record says the answer came from away",
              bool(await until(lambda: "The person answered from away (Flight Deck)." in record(), 3)), "; ".join(record()[-3:]))
        check("and the question is gone from Flight Deck", bool(await until(empty, 5)))

        going = asyncio.create_task(act("press", {"app": fx, "find": "Send"}))
        q = (await until(asks, 10) or [None])[0]
        if q:
            await answer(q, "Don't")
        out = await going
        check("it asks again for the next one; “Don't” from away is a no", bool(q) and out.get("code") == "refused" and sent() == n + 1,
              out.get("error", ""), out["_ms"])

        # The answer comes after the agent's request stopped waiting.
        late = await act("press", {"app": fx, "find": "Send"}, wait=13)
        q = (await asks() or [None])[0]
        check("no answer in time: the agent hears the person was asked through Flight Deck too, and nothing is sent",
              late.get("code") == "asked" and "through their Flight Deck" in late.get("error", "") and "PC" in late.get("error", "")
              and sent() == n + 1 and bool(q), late.get("error", ""), late["_ms"])
        if q:
            check("the question is still open, and they answer it now", await answer(q, "Allow this once") == 200)
            await asyncio.sleep(0.4)
        again = await act("press", {"app": fx, "find": "Send"})
        check("the same step, sent again, uses that answer at once — nobody is asked twice",
              bool(again.get("ok")) and sent() == n + 2 and again["_ms"] < 5000 and await empty(), again.get("error", ""), again["_ms"])
        once = asyncio.create_task(act("press", {"app": fx, "find": "Send"}, wait=13))
        q = (await until(asks, 10) or [None])[0]
        out = await once
        check("that answer was for one step: the next one asks again", bool(q) and out.get("code") == "asked" and sent() == n + 2,
              out.get("error", ""))

        # The yes is for what the person was shown: the agent doing something else first ends the question.
        other = await act("press", {"app": fx, "find": "Press me"})
        taken = bool(await until(empty, 5))
        check("the agent goes on to another step that changes something: its question is taken back, and a late yes is nobody's",
              bool(other.get("ok")) and taken and bool(q) and await answer(q, "Allow this once") == 404, other.get("error", ""), other["_ms"])
        anew = await act("press", {"app": fx, "find": "Send"}, wait=13)
        q2 = (await asks() or [None])[0]
        check("so the step asks anew", anew.get("code") == "asked" and bool(q2) and bool(q) and q2["id"] != q["id"] and sent() == n + 2,
              anew.get("error", ""))
        await client.post("/fd/mac-hands/agent/turn-over", headers=agent)
        check("the end of the agent's run ends its question too", bool(await until(empty, 5))
              and bool(q2) and await answer(q2, "Allow this once") == 404)
        seen_after = await act("press", {"app": fx, "find": "Send"}, wait=13)
        check("a new run asks for itself", seen_after.get("code") == "asked" and sent() == n + 2, seen_after.get("error", ""))

        # Somebody is at the PC after all.
        going = asyncio.create_task(act("press", {"app": fx, "find": "Send"}))
        await asyncio.sleep(1.5)
        await pc.say("click:yes")
        out = await going
        check("a click at the PC still counts, and takes the question back from Flight Deck",
              bool(out.get("ok")) and sent() == n + 3 and bool(await until(empty, 5)), out.get("error", ""), out["_ms"])

        # Away mode off.
        await pc.say("back")
        off = bool(await until(lambda: not mh.connections("person")[0].away, 5))
        refused = await act("look", {"app": fx})
        check("away mode off at the PC: a turn from Telegram gets nothing there, in a PC's words", off and refused.get("code") == "away_off"
              and "Telegram" in refused.get("error", "") and "Captain for Windows › Settings › Away mode" in refused.get("error", "")
              and "Mac" not in refused.get("error", ""), refused.get("error", ""), refused["_ms"])
        at_pc = await act("press", {"app": fx, "find": "Send"}, origin="web", wait=13)
        check("a turn in Flight Deck works as before: its question stays at the PC, unanswered there",
              at_pc.get("code") == "no_answer" and sent() == n + 3 and await empty(), at_pc.get("error", ""), at_pc["_ms"])
        await pc.say("away")
        await until(lambda: mh.connections("person")[0].away, 5)
        told = (await client.post("/fd/mac-hands/away-off", headers=person, json={})).json()
        check("Flight Deck can turn it off on the PC", told == {"ok": True, "macs": 1}
              and bool(await until(lambda: pc.last().get("away") is False, 5)) and "Away mode is off." in record(), "; ".join(record()[-2:]))
    finally:
        await pc.stop()

    # An app that has to be asked for.
    app_answers = ["Not now", "Only now", "Allow for the next 30 min", "Always allow"]
    pc = App(binary, base, token, "--away", "--ask-app")
    try:
        await pc.start()
        await until(lambda: pc.last("started") or pc.last("error"), 20)
        fx = (pc.last("started") or {}).get("fixture", "")
        if not fx or not await until(lambda: bool(mh.connections("person")) and mh.connections("person")[0].away, 15):
            check("the app started again, asking for its app", False, json.dumps(pc.last("error")))
            return report()
        going = asyncio.create_task(act("look", {"app": fx}))
        q = (await until(asks, 10) or [None])[0]
        check("an app the agent wasn't let into: from away it can be “Not now”, “Only now”, for 30 min or always, never “Never”",
              bool(q) and q["questions"][0]["question"].startswith("Let Scout use") and q["questions"][0]["choices"] == app_answers
              and "said at the PC" in q["questions"][0].get("help", ""), json.dumps(q, ensure_ascii=False)[:300] if q else "no question")
        if q:
            await answer(q, "Not now")
        out = await going
        check("“Not now”: not this time", out.get("code") == "not_allowed", out.get("error", ""), out["_ms"])
        going = asyncio.create_task(act("look", {"app": fx}))
        q = (await until(asks, 10) or [None])[0]
        if q:
            await answer(q, "Only now")
        out = await going
        check("asked again, “Only now”: it reads the window", bool(q) and bool(out.get("ok")), out.get("error", ""), out["_ms"])
        more = await act("look", {"app": fx})
        check("and goes on in that app without asking again", bool(more.get("ok")) and await empty(), more.get("error", ""), more["_ms"])
    finally:
        await pc.stop()

    # Away mode off, the PC used through a remote connection: its clicks don't answer the question there.
    pc = App(binary, base, token, "--ask-app", remote=True)
    try:
        await pc.start()
        await until(lambda: pc.last("started") or pc.last("error"), 20)
        fx = (pc.last("started") or {}).get("fixture", "")
        if not fx or not await until(lambda: bool(mh.connections("person")), 15):
            check("the app started again, used through a remote connection", False, json.dumps(pc.last("error")))
            return report()
        going = asyncio.create_task(act("look", {"app": fx}, origin="web"))
        q = (await until(asks, 10) or [None])[0]
        remote = [a.remote for a in mac_away._OPEN.values()]
        check("used through a remote connection, away mode off: the question reaches Flight Deck all the same",
              bool(q) and not mh.connections("person")[0].away and remote == [True]
              and q["questions"][0]["question"].startswith("Let Scout use") and q["questions"][0]["choices"] == app_answers,
              json.dumps(q, ensure_ascii=False)[:300] if q else "no question")
        if q:
            await answer(q, "Only now")
        out = await going
        check("and the answer from there counts: it reads the window", bool(q) and bool(out.get("ok")), out.get("error", ""), out["_ms"])
        check("the PC's record says the answer came remotely", any("answered remotely" in line for line in record()),
              "; ".join(record()[-3:]))
        return report()
    finally:
        await pc.stop()
        await client.aclose()
        server.should_exit = True
        await serving
        await db.close()
        set_auth_db(prev)


def report() -> int:
    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed}, ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    try:
        code = asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else str(EXE_DEFAULT)))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(code)
