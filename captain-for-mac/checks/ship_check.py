"""The app's version and the update note, end to end (hands plan H8).

Starts the deck's own routes for the Mac and for Connections on a spare port
with a database of its own, gives that deck a build to hand out (a stand-in
zip, described the way ``build.sh`` describes one), and starts a debug build of
the app against it (``--hands-link``: the real channel), told to call itself
an older, the same and a newer version in turn.

Checked: the app says its version when it connects, the deck keeps it and
shows it under Connections with "update" / "same" / "ahead"; the deck answers
with the version it hands out, and the app works out for itself whether that is
newer and offers it; "Later" puts that version off; a development build is
offered nothing and its word isn't kept as a version; a deck that doesn't know
which version its zip is says nothing about it.

Nothing of the person's is read or changed: the app keeps nothing in this
mode, and no window is worked. No real pointer or key is used.

    swift build
    <repo>/.venv/bin/python captain-for-mac/checks/ship_check.py [path to the debug binary]

Exit code 0 when every check passes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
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

    async def __aenter__(self) -> "App":
        env = {**os.environ, "CAPTAIN_FOR_MAC_TOKEN": self.token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"}
        env.pop("CAPTAIN_FOR_MAC_VERSION_AS", None)
        if self.version:
            env["CAPTAIN_FOR_MAC_VERSION_AS"] = self.version
        self.proc = await asyncio.create_subprocess_exec(
            self.binary, "--hands-link", "--nobody", "-deckURL", self.deck,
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

    def update(self) -> dict:
        state = next((e for e in reversed(self.events) if e.get("event") == "state"), {})
        return state.get("update") or {}

    def connected(self) -> bool:
        state = next((e for e in reversed(self.events) if e.get("event") == "state"), {})
        return str(state.get("link") or "").lower().startswith("connected")

    async def say(self, word: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((word + "\n").encode())
        await self.proc.stdin.drain()

    async def __aexit__(self, *exc) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await self.say("quit")
                await asyncio.wait_for(self.proc.wait(), 5)
            except Exception:
                self.proc.kill()
        if self.reader:
            self.reader.cancel()


async def until(what, seconds: float = 15.0):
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
    tmp = Path(tempfile.mkdtemp(prefix="captain-ship-"))
    db = FlightDeckDB(tmp / "fd.db")
    await db.init()
    prev = fd_auth._db
    set_auth_db(db)
    os.environ["FD_AUTH_ENABLED"] = "true"
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES ('person', 'person@example.test', 'x', 'The Person', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()

    # The deck's build: a stand-in zip, described as build.sh describes one. Nothing of a real deck's is touched.
    built = tmp / "Captain-for-Mac.zip"
    built.write_bytes(b"PK-a-stand-in-for-the-app")
    desc = tmp / "Captain-for-Mac.json"

    def describe(version: str | None) -> None:
        if version is None:
            desc.unlink(missing_ok=True)
        else:
            desc.write_text(json.dumps({"version": version, "build": "1", "signed": "", "notarized": False,
                                        "sha256": hashlib.sha256(built.read_bytes()).hexdigest()}), encoding="utf-8")
        bc._mac_app_seen = None

    bc.mac_app_zip = lambda: built
    bc._versions = None
    bc._versions_path = lambda: tmp / "browser-versions.json"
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
    await db.create_pat("person", hash_token(token), "Desktop · Check Mac")

    async def row() -> dict:
        listed = (await client.get("/fd/browsers", headers=person)).json()
        mac = next((b for b in listed["browsers"] if b.get("kind") == "desktop"), {})
        return {"version": mac.get("version"), "state": mac.get("version_state"), "served": listed.get("mac_app_version"),
                "notarized": listed.get("mac_app_notarized")}

    try:
        got = await row()
        check("before the app ever connected, the deck knows its own copy and nothing of the Mac's",
              got == {"version": "", "state": "", "served": "0.2.0", "notarized": False}, json.dumps(got))

        async with App(binary, base, token, "0.1.0") as mac:
            if not await until(mac.connected):
                check("the app connected to the deck", False, json.dumps(mac.events[-3:]))
                return report()
            up = await until(lambda: mac.update() if mac.update().get("served") else None) or mac.update()
            check("an older app hears which version the deck hands out, and offers it",
                  up.get("mine") == "0.1.0" and up.get("served") == "0.2.0" and up.get("state") == "update" and up.get("offer") is True
                  and up.get("line") == "Captain for Mac 0.2.0 is ready — this one is 0.1.0.", json.dumps(up))
            got = await row()
            check("Connections shows that Mac's version, and that a newer one is ready",
                  got == {"version": "0.1.0", "state": "update", "served": "0.2.0", "notarized": False}, json.dumps(got))
            await mac.say("later")
            later = await until(lambda: mac.update() if mac.update().get("offer") is False else None, 5) or mac.update()
            check("“Later” stops the app bringing that version up; it still knows of it",
                  later.get("offer") is False and later.get("state") == "update", json.dumps(later))
            got = (await client.get("/fd/clip/mac-app.zip")).content
            check("the download the app would open is the deck's own copy", got == built.read_bytes())

        got = await row()
        check("with the app closed, Connections still shows the version it last said", got["version"] == "0.1.0" and got["state"] == "update",
              json.dumps(got))

        async with App(binary, base, token, "0.2.0") as mac:
            up = await until(lambda: mac.update() if mac.update().get("served") else None) or mac.update()
            got = await row()
            check("the same version: nothing is offered, and Connections says nothing more",
                  up.get("state") == "same" and up.get("offer") is False and got["version"] == "0.2.0" and got["state"] == "same",
                  json.dumps([up, got]))

        async with App(binary, base, token, "0.3.0") as mac:
            up = await until(lambda: mac.update() if mac.update().get("served") else None) or mac.update()
            got = await row()
            check("an app newer than the deck's copy says the deck needs updating, and so does Connections",
                  up.get("state") == "ahead" and up.get("offer") is False and "newer than your Flight Deck's copy (0.2.0)" in up.get("line", "")
                  and got["version"] == "0.3.0" and got["state"] == "ahead", json.dumps([up, got]))

        async with App(binary, base, token) as mac:                     # as built: "dev"
            up = await until(lambda: mac.update() if mac.update().get("served") else None) or mac.update()
            got = await row()
            check("a development build hears the deck's version, is offered nothing, and its word isn't kept as a version",
                  up.get("mine") == "dev" and up.get("served") == "0.2.0" and up.get("state") == "" and up.get("offer") is False
                  and got["version"] == "0.3.0", json.dumps([up, got]))

        describe(None)                                                  # a zip nobody described
        async with App(binary, base, token, "0.1.0") as mac:
            await until(mac.connected)
            await asyncio.sleep(0.5)
            up, got = mac.update(), await row()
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
    print(json.dumps({"ok": not failed, "passed": len(CHECKS) - len(failed), "failed": failed, "checks": CHECKS},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else str(here / ".build" / "debug" / "CaptainForMac"))))
