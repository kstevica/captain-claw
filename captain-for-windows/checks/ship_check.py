"""The app's version and the update note, end to end, on Captain for Windows (W6; the Mac's
``captain-for-mac/checks/ship_check.py``).

Starts the deck's own routes for the hands and for Connections on a spare port, with a database, data folder and
home of their own, gives that deck a build to hand out (a stand-in zip, described the way ``build.ps1`` describes
one), and starts a debug build of the app against it (``--hands-link``: the real channel), told to call itself an
older, the same and a newer version in turn.

Checked: the app says its version when it connects, the deck keeps it and shows it under Connections against the
Windows app (never the Mac's) with "update" / "same" / "ahead"; the deck answers with the version it hands out and
who signed it, and the app works out for itself whether that is newer and offers it; "Later" puts that version off;
a development build is offered nothing and its word isn't kept as a version; a deck that doesn't know which version
its zip is says nothing about it; asking who it is says the same; the download is the deck's own zip.

Nothing of the person's is read or changed: the app keeps nothing in this mode, and only its own fixture window
opens (behind). No real pointer or key is used.

    dotnet build captain-for-windows/CaptainForWindows.sln
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\ship_check.py [path to CaptainForWindows.exe]

Exit code 0 when every check passes.
"""

from __future__ import annotations

import asyncio
import hashlib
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
TMP = Path(tempfile.mkdtemp(prefix="captain-w6-ship-"))
for var in ("HOME", "USERPROFILE"):
    os.environ[var] = str(TMP / "home")
(TMP / "home").mkdir()
os.environ["FD_DATA_DIR"] = str(TMP / "fd-data")
os.environ.pop("FD_WIN_APP_URL", None)
os.environ.pop("FD_MAC_APP_URL", None)
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from captain_claw.flight_deck import auth as fd_auth  # noqa: E402
from captain_claw.flight_deck import browser_clip as bc  # noqa: E402
from captain_claw.flight_deck import mac_hands as mh  # noqa: E402
from captain_claw.flight_deck import speaker_grants  # noqa: E402
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db  # noqa: E402
from captain_claw.flight_deck.db import FlightDeckDB  # noqa: E402

CHECKS: list[dict] = []


def check(name: str, ok: bool, note: str = "") -> bool:
    row = {"check": name, "ok": bool(ok)}
    if note:
        row["note"] = note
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
    """The debug build, with its lines of JSON read as they come."""

    def __init__(self, binary: str, deck: str, token: str, version: str = ""):
        self.binary, self.deck, self.token, self.version = binary, deck, token, version
        self.proc: asyncio.subprocess.Process | None = None
        self.events: list[dict] = []
        self.reader: asyncio.Task | None = None

    async def __aenter__(self) -> App:
        env = {**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": self.token, "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1",
               "CAPTAIN_FOR_WINDOWS_HOME": str(TMP / "app-home")}
        env.pop("CAPTAIN_FOR_WINDOWS_VERSION_AS", None)
        if self.version:
            env["CAPTAIN_FOR_WINDOWS_VERSION_AS"] = self.version
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "--nobody", "-deckURL", self.deck, "--files", str(TMP / "files"),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=env)
        self.reader = asyncio.create_task(self._read())
        return self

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

    def _state(self) -> dict:
        return next((e for e in reversed(self.events) if e.get("event") == "state"), {})

    def update(self) -> dict:
        return self._state().get("update") or {}

    def connected(self) -> bool:
        return self._state().get("connected") is True

    async def say(self, word: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((word + "\n").encode())
        await self.proc.stdin.drain()

    async def __aexit__(self, *exc) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await self.say("quit")
                await asyncio.wait_for(self.proc.wait(), 10)
            except Exception:
                self.proc.kill()
                await self.proc.wait()
        if self.reader:
            self.reader.cancel()


async def until(what, seconds: float = 20.0):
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

    # The deck's build: a stand-in zip, described as build.ps1 describes one. Nothing of a real deck's is touched.
    built = TMP / "Captain-for-Windows.zip"
    built.write_bytes(b"PK-a-stand-in-for-the-pc-app")
    desc = TMP / "Captain-for-Windows.json"

    def describe(version: str | None, signed: str = "Example Publisher") -> None:
        if version is None:
            desc.unlink(missing_ok=True)
        else:
            desc.write_text(json.dumps({"version": version, "build": "1", "signed": signed, "signer": signed,
                                        "trusted": bool(signed), "timestamped": bool(signed), "self_contained": True,
                                        "sha256": hashlib.sha256(built.read_bytes()).hexdigest()}), encoding="utf-8")
        bc._win_app_seen = None

    bc.win_app_zip = lambda: built
    bc.mac_app_zip = lambda: None                 # the Mac's build, if this checkout has one, isn't the PC's business
    bc._versions = None
    bc._versions_path = lambda: TMP / "browser-versions.json"
    describe("0.2.0")

    app = FastAPI()
    app.add_middleware(speaker_grants.GrantGuardMiddleware)
    for router in (mh.router, mh.agent_router, mh.owner_router, bc.router, bc.owner_router):
        app.include_router(router)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    serving = asyncio.create_task(server.serve())
    await until(lambda: server.started, 5)
    base = f"http://127.0.0.1:{port}"
    client = httpx.AsyncClient(base_url=base, timeout=30)
    person = {"Authorization": f"Bearer {create_access_token('person')}"}
    token = new_pat()
    await db.create_pat("person", hash_token(token), "Desktop · Check PC")
    pc = {"Authorization": f"Bearer {token}"}

    async def row() -> dict:
        listed = (await client.get("/fd/browsers", headers=person)).json()
        mine = next((b for b in listed["browsers"] if b.get("kind") == "desktop"), {})
        return {"os": mine.get("os"), "version": mine.get("version"), "state": mine.get("version_state"),
                "served": listed.get("win_app_version"), "signed": listed.get("win_app_signed")}

    try:
        got = await row()
        check("before the app ever connected, the deck knows its own copy and nothing of the PC's",
              got["version"] == "" and got["state"] == "" and got["served"] == "0.2.0" and got["signed"] == "Example Publisher",
              json.dumps(got))

        async with App(binary, base, token, "0.1.0") as win:
            if not await until(win.connected):
                check("the app connected to the deck", False, json.dumps(win.events[-3:]))
                return report()
            up = await until(lambda: win.update() if win.update().get("served") else None) or win.update()
            check("an older app hears which version the deck hands out, and offers it",
                  up.get("mine") == "0.1.0" and up.get("served") == "0.2.0" and up.get("state") == "update" and up.get("offer") is True
                  and up.get("line") == "Captain for Windows 0.2.0 is ready — this one is 0.1.0.", json.dumps(up))
            got = await row()
            check("Connections shows it is a PC, its version, and that a newer one is ready",
                  got["os"] == "windows" and got["version"] == "0.1.0" and got["state"] == "update" and got["served"] == "0.2.0",
                  json.dumps(got))
            await win.say("later")
            later = await until(lambda: win.update() if win.update().get("offer") is False else None, 5) or win.update()
            check("“Later” stops the app bringing that version up; it still knows of it",
                  later.get("offer") is False and later.get("state") == "update", json.dumps(later))
            got = (await client.get("/fd/clip/win-app.zip")).content
            check("the download the app would open is the deck's own copy", got == built.read_bytes())
            me = (await client.get("/fd/clip/me?v=0.1.0&os=windows", headers=pc)).json()
            check("asking who it is says the same: the version, that it is the deck's own build, and who signed it",
                  me.get("win_app") == {"version": "0.2.0", "yours": "0.1.0", "state": "update", "signed": "Example Publisher",
                                        "download": True, "own": True} and "mac_app" not in me, json.dumps(me.get("win_app")))

        got = await row()
        check("with the app closed, Connections still shows the version it last said",
              got["version"] == "0.1.0" and got["state"] == "update", json.dumps(got))

        async with App(binary, base, token, "0.2.0") as win:
            up = await until(lambda: win.update() if win.update().get("served") else None) or win.update()
            got = await row()
            check("the same version: nothing is offered, and Connections says nothing more",
                  up.get("state") == "same" and up.get("offer") is False and got["version"] == "0.2.0" and got["state"] == "same",
                  json.dumps([up, got]))

        async with App(binary, base, token, "0.3.0") as win:
            up = await until(lambda: win.update() if win.update().get("served") else None) or win.update()
            got = await row()
            check("an app newer than the deck's copy says the deck needs updating, and so does Connections",
                  up.get("state") == "ahead" and up.get("offer") is False
                  and "newer than your Flight Deck's copy (0.2.0)" in up.get("line", "")
                  and got["version"] == "0.3.0" and got["state"] == "ahead", json.dumps([up, got]))

        async with App(binary, base, token) as win:                     # as built: "dev"
            up = await until(lambda: win.update() if win.update().get("served") else None) or win.update()
            got = await row()
            check("a development build hears the deck's version, is offered nothing, and its word isn't kept as a version",
                  up.get("mine") == "dev" and up.get("served") == "0.2.0" and up.get("state") == "" and up.get("offer") is False
                  and got["version"] == "0.3.0", json.dumps([up, got]))

        describe("0.2.0", signed="")                                    # a build nobody signed
        got = await row()
        check("an unsigned build: the deck says nobody signed it", got["served"] == "0.2.0" and got["signed"] == "", json.dumps(got))

        describe(None)                                                  # a zip nobody described
        async with App(binary, base, token, "0.1.0") as win:
            await until(win.connected)
            await asyncio.sleep(0.5)
            up, got = win.update(), await row()
            check("a deck that doesn't know which version its zip is says nothing, and the app offers nothing",
                  up.get("served") == "" and up.get("state") == "" and up.get("offer") is False
                  and got["served"] == "" and got["state"] == "" and got["version"] == "0.1.0", json.dumps([up, got]))
        return report()
    finally:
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
