"""W1's ask, end to end: Captain for Windows against a Flight Deck of its own.

Starts the deck's clip routes (``browser_clip.py``) on a spare port with a database, data folder and home of
their own, and a stand-in agent that answers from the files the ask sent it (screen.md, selection.md). Then:

1. Notepad: a file of this check's own in a tab of its own, words selected in it. The app pairs with the deck
   (``--selftest --pair``; this check approves the code as the person would), asks about the window, follows the
   run to its answer and asks a follow-up.
2. Edge: a page of this check's own, served here, in an Edge with a profile of its own. A sentence in the page's
   text area is selected; the app asks with the "Improve" action and pastes the answer back over it (the
   person's clipboard is put back after).
3. Chrome (when it's installed): the same page in a Chrome with a profile of its own, a paragraph selected by the
   page itself. Once woken, Chrome shares its page through UI Automation as Edge does.
4. An app that doesn't share: the fixture's "closed" window (drawn words, one line selected, Ctrl+C copies it).
   The text is read off the screen (OCR) and the selection copied: the person's clipboard put back as it was, and
   the copy taken out of their clipboard history.

Every check is about what reached the agent (the text, the selection, the address, the turn's source) and what
the panel followed (the answer, the follow-up, the paste). Nothing of the person's is read or changed: the deck's
data is a temporary folder, and only this check's Notepad tab and Edge window are read or worked; the Notepad tab
is closed after, and so are Edge, Chrome and the fixture.

    dotnet build captain-for-windows/CaptainForWindows.sln
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\w1_ask_check.py [path to CaptainForWindows.exe]

Exit code 0 when every check passes. Prints one JSON line per check, then a summary.
"""

from __future__ import annotations

import asyncio
import ctypes
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE_DEFAULT = ROOT / "captain-for-windows/src/CaptainForWindows/bin/Debug/net10.0-windows10.0.22621.0/CaptainForWindows.exe"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
# Windows 11's Notepad (tabs) through its app alias: a plain "notepad.exe" from here can start the classic one.
NOTEPAD = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WindowsApps/notepad.exe"

# Nothing of the person's deck: its data, its keys and Captain's home are this check's own (as tests/conftest.py
# does). The app itself runs with the environment as it was, and a settings folder of its own.
PERSON_ENV = dict(os.environ)
TMP = Path(tempfile.mkdtemp(prefix="captain-w1-check-"))
for var in ("HOME", "USERPROFILE"):
    os.environ[var] = str(TMP / "home")
(TMP / "home").mkdir()
os.environ["FD_DATA_DIR"] = str(TMP / "fd-data")
os.environ["FD_DATA_KEY_FILE"] = str(TMP / "data_key")
os.environ["FD_AGENT_MEMORY_LIMIT_MB"] = "-1"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["FD_AUTH_ENABLED"] = "true"
os.environ.pop("CAPTAIN_CLAW_FD_HOME", None)
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
import websockets  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from captain_claw.flight_deck import agent_idle, mcp_server_routes, usage_quota  # noqa: E402
from captain_claw.flight_deck import browser_clip as bc  # noqa: E402
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db  # noqa: E402
from captain_claw.flight_deck.db import FlightDeckDB  # noqa: E402

CHECKS: list[dict] = []

NOTE_NAME = "w1-check-notes.txt"
NOTE_TEXT = ("Quarterly notes\r\n\r\nThe launch moves to March because the supplier is late.\r\n"
             "Budget stays at 40 units; the team agreed on Tuesday.\r\nOpen question: who signs off the new date?\r\n")
NOTE_PICK = "the supplier is late"
FOLLOW = "And who signs off the new date?"
FOLLOW_ANSWER = "The notes leave it open: **nobody** is named to sign off the new date yet."
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Harbour trip plan</title>
<style>body{font:18px Segoe UI,sans-serif;max-width:760px;margin:40px auto} textarea{width:100%;height:120px;font:16px Segoe UI}</style>
</head><body>
<h1>Harbour trip plan</h1>
<p id="ferry">The ferry leaves at nine from the north pier. Bring a coat; the wind on deck is cold even in June.</p>
<h2>Lunch</h2>
<p>We eat at the fish market near the old lighthouse, then walk back along the sea wall.</p>
<h2>Your note</h2>
<textarea id="note">i think we shud leave erlier becuse the ferry fills up fast on saturdays</textarea>
<script>
// #pick: the page selects its first paragraph itself (Chrome's page can't be selected in from outside).
if (location.hash === "#pick") addEventListener("load", () => {
  const r = document.createRange(); r.selectNodeContents(document.getElementById("ferry"));
  getSelection().removeAllRanges(); getSelection().addRange(r);
});
</script>
</body></html>
"""
PAGE_PICK = "i think we shud leave erlier becuse the ferry fills up fast on saturdays"
PAGE_FIXED = "I think we should leave earlier because the ferry fills up fast on Saturdays."
FERRY = "The ferry leaves at nine from the north pier. Bring a coat; the wind on deck is cold even in June."
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
FIXTURE = ROOT / "captain-for-windows/src/Captain.Fixture/bin/Debug/net10.0-windows10.0.22621.0/Captain.Fixture.exe"
CLOSED_PICK = "Payment is due within 45 days of delivery."   # ClosedFixture.Selected


def check(name: str, ok: bool, note: str = "") -> bool:
    row = {"check": name, "ok": bool(ok)}
    if note:
        row["note"] = note
    CHECKS.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return bool(ok)


def selected(md: str) -> str:
    """selection.md's text, without its "# Selected in <app> — <window>" heading (the Mac's format)."""
    return md.split("\n\n", 1)[1].strip() if md.startswith("# Selected in ") and "\n\n" in md else md.strip()


def clipboard_fingerprint() -> str:
    """A hash of the person's clipboard text (never the text): the same before and after means it was put back."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "$t = Get-Clipboard -Raw; if ($t -eq $null) { 'none' } else { "
                        "[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash("
                        "[Text.Encoding]::UTF8.GetBytes($t))) }"], capture_output=True, text=True, timeout=30)
    return r.stdout.strip()


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ── The stand-in agent ───────────────────────────────────────────────


class Agent:
    """An agent's /ws, as tests/test_flight_deck/test_browser_clip.py's _FakeAgent: welcome, then for each chat
    frame the steps of a turn and an answer made from the files the ask sent."""

    def __init__(self, vfs: Path):
        self.vfs = vfs
        self.frames: list[dict] = []
        self.read: list[dict] = []

    def file(self, path: str) -> str:
        # vfs:screen-clips/<folder>/<name> → the person's folder in this check's VFS.
        rel = path.removeprefix("vfs:")
        f = self.vfs / rel
        return f.read_text(encoding="utf-8") if f.is_file() else ""

    def answer(self, frame: dict) -> str:
        files = {Path(p).name: self.file(p) for p in frame.get("file_paths") or []}
        screen, picked = files.get("screen.md", ""), selected(files.get("selection.md", ""))
        self.read.append({"screen": screen, "selection": picked, "content": frame.get("content", "")})
        if FOLLOW in frame.get("content", ""):
            return FOLLOW_ANSWER
        if "shud" in picked:
            return PAGE_FIXED
        app = (re.search(r"^- App: (.+)$", screen, re.M) or [None, "?"])[1]
        on_screen = screen.split("## On screen", 1)[-1].strip().splitlines()
        first = next((ln for ln in on_screen if ln.strip()), "")
        return f"I read **{app}**. You selected “{picked.strip()}”; the window starts with “{first.strip()}”."

    async def handler(self, ws):
        await ws.send(json.dumps({"type": "welcome", "session": {"id": "s1"}}))
        async for raw in ws:
            frame = json.loads(raw)
            if frame.get("type") == "command":
                await ws.send(json.dumps({"type": "command_result", "command": frame["command"], "content": "ok"}))
                continue
            if frame.get("type") != "chat":
                continue
            self.frames.append(frame)
            mid = frame.get("client_msg_id")
            text = self.answer(frame)
            await ws.send(json.dumps({"type": "status", "status": "thinking", "client_msg_id": mid}))
            await ws.send(json.dumps({"type": "chat_message", "role": "user", "content": frame["content"]}))
            await ws.send(json.dumps({"type": "thinking", "text": "Reading: screen.md", "tool": "read", "phase": "start"}))
            await asyncio.sleep(0.6)
            await ws.send(json.dumps({"type": "narration", "text": "Looking at what you selected"}))
            await asyncio.sleep(0.6)
            await ws.send(json.dumps({"type": "response_stream", "text": text[:12], "label": "conversation"}))
            await asyncio.sleep(0.3)
            await ws.send(json.dumps({"type": "chat_message", "role": "assistant", "content": text}))
            await ws.send(json.dumps({"type": "status", "status": "ready"}))


# ── The deck ─────────────────────────────────────────────────────────


async def start_deck(agent_port: int) -> tuple[uvicorn.Server, asyncio.Task, FlightDeckDB, int]:
    db = FlightDeckDB(TMP / "fd.db")
    await db.init()
    set_auth_db(db)
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES ('person', 'person@example.test', 'x', 'The Person', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()
    bc._pairs = {}
    bc._runs = {}
    bc._versions = None
    bc._versions_path = lambda: TMP / "browser-versions.json"

    def clip_root(user_id, project=bc.CLIP_PROJECT):
        root = TMP / "vfs" / user_id / project
        root.mkdir(parents=True, exist_ok=True)
        return root

    bc._clip_root = clip_root
    mcp_server_routes._user_agents = lambda user_id: [
        {"name": "Scout", "slug": "scout", "port": agent_port, "host": "127.0.0.1", "status": "running", "kind": "process"},
    ] if user_id == "person" else []
    bc._agent_auth = lambda port: ""

    async def upload_image(host, port, auth, name, blob):
        return ["/agent/saved/downloads/s1/screenshot-1.png"]

    bc._upload_image = upload_image

    async def no_wake(port, host="localhost"):
        return False

    agent_idle.wake_port = no_wake

    async def admit(user, text, **kw):
        return True, None

    usage_quota.admit_message = admit
    app = FastAPI()
    app.include_router(bc.router)
    app.include_router(bc.owner_router)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    return server, task, db, port


# ── The app ──────────────────────────────────────────────────────────


async def run_app(exe: str, args: list[str], env: dict, on_object=None, seconds: float = 180) -> list[dict]:
    """Runs a tool of the app and gives back the JSON objects it printed (several, as they came)."""
    proc = await asyncio.create_subprocess_exec(exe, *args, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL, env=env)
    dec = json.JSONDecoder()
    buf, out = "", []
    end = time.monotonic() + seconds
    assert proc.stdout
    while True:
        try:
            chunk = await asyncio.wait_for(proc.stdout.read(4096), max(0.1, end - time.monotonic()))
        except asyncio.TimeoutError:
            proc.kill()
            out.append({"error": "the app took too long"})
            break
        if not chunk:
            break
        buf += chunk.decode("utf-8", "replace")
        while True:
            s = buf.lstrip()
            if not s:
                buf = ""
                break
            try:
                obj, n = dec.raw_decode(s)
            except ValueError:
                buf = s
                break
            buf = s[n:]
            out.append(obj)
            if on_object:
                await on_object(obj)
    await proc.wait()
    return out


def tool(exe: str, *args: str) -> dict:
    """A quick tool of the app (--select-text, --read, --close-tab): its JSON."""
    r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", timeout=60, env=PERSON_ENV)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": (r.stdout or r.stderr)[-400:]}


# ── Windows of this check's own ──────────────────────────────────────

user32 = ctypes.windll.user32


def windows_titled(words: str) -> list[int]:
    found: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def each(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if words in buf.value:
                found.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    return found


def until(what, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.2)
    return bool(what())


class Page(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


async def main(exe: str) -> int:
    agent = Agent(TMP / "vfs" / "person")
    agent_server = await websockets.serve(agent.handler, "127.0.0.1", 0)
    agent_port = agent_server.sockets[0].getsockname()[1]
    server, server_task, db, port = await start_deck(agent_port)
    deck = f"http://127.0.0.1:{port}"
    jwt = {"Authorization": f"Bearer {create_access_token('person')}"}
    client = httpx.AsyncClient(base_url=deck, timeout=10)
    app_env = {**PERSON_ENV, "CAPTAIN_FOR_WINDOWS_HOME": str(TMP / "app-home"), "CAPTAIN_FOR_WINDOWS_DECK": deck,
               "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1"}
    app_env.pop("CAPTAIN_FOR_WINDOWS_TOKEN", None)

    # The page, served here.
    (TMP / "page").mkdir()
    (TMP / "page" / "index.html").write_text(PAGE, encoding="utf-8")
    page_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: Page(*a, directory=str(TMP / "page"), **k))
    threading.Thread(target=page_server.serve_forever, daemon=True).start()
    page_url = f"http://127.0.0.1:{page_server.server_address[1]}/"

    note = TMP / NOTE_NAME
    note.write_bytes(NOTE_TEXT.encode("utf-8"))
    edge: subprocess.Popen | None = None
    chrome: subprocess.Popen | None = None
    # Notepad keeps one window for the person's tabs: when it wasn't open before, it's closed again after (it keeps
    # their tabs for next time); when it was, only this check's tab is closed.
    notepad_before = bool(windows_titled(" - Notepad"))
    edge_profile = TMP / "edge-profile"
    try:
        # ── 1. Notepad: pair, ask, follow the run, follow up ──
        subprocess.Popen([str(NOTEPAD) if NOTEPAD.exists() else "notepad.exe", str(note)], env=PERSON_ENV)
        check("notepad: the check's file is open in a tab of its own",
              until(lambda: windows_titled(f"{NOTE_NAME} - Notepad"), 15))
        picked = tool(exe, "--select-text", "notepad", "--title", NOTE_NAME, "--text", NOTE_PICK)
        check("notepad: words selected in it", picked.get("selected") is True, json.dumps(picked))

        approved: dict = {}

        async def on_object(obj):
            code = obj.get("pair_code")
            if not code:
                return
            info = (await client.get("/fd/browsers/pair", params={"code": code}, headers=jwt)).json()
            approved["info"] = info
            approved["result"] = (await client.post("/fd/browsers/pair", json={"code": code}, headers=jwt)).json()

        out = await run_app(exe, ["--selftest", "What should I check here?", "--pair", "--front", "notepad",
                                  "--title", NOTE_NAME, "--point-center", "--followup", FOLLOW,
                                  "--out", str(TMP / "shots-notepad")], app_env, on_object)
        res = out[-1] if out else {}
        info = approved.get("info") or {}
        check("pairing: the deck sees Captain for Windows asking", info.get("os") == "windows"
              and str(info.get("browser", "")).startswith("Captain for Windows on "), json.dumps(info))
        check("pairing: approved, and the app is connected",
              (approved.get("result") or {}).get("status") == "approved" and res.get("paired") is True
              and res.get("connected") is True, json.dumps({k: res.get(k) for k in ("paired", "pair_note", "me_error")}))
        rows = (await client.get("/fd/browsers", headers=jwt)).json()
        rows = rows.get("browsers", rows) if isinstance(rows, dict) else rows
        pc = [r for r in rows if isinstance(r, dict) and r.get("kind") == "desktop"]
        check("flight deck lists it as Captain for Windows", len(pc) == 1 and pc[0].get("os") == "windows",
              json.dumps(pc, ensure_ascii=False)[:400])
        check("the panel shows the agent and the deck's actions",
              res.get("agent") == "Scout" and "rewrite" in (res.get("actions") or []),
              json.dumps({k: res.get(k) for k in ("agent", "actions")}))
        cap = res.get("captured") or {}
        check("notepad: captured through UI Automation, with the selection",
              cap.get("app") == "Notepad" and cap.get("text_from") == "accessibility"
              and cap.get("selection_chars") == len(NOTE_PICK), json.dumps(cap, ensure_ascii=False)[:600])
        first = agent.read[0] if agent.read else {}
        check("notepad: the agent got the window's text", "The launch moves to March because the supplier is late."
              in first.get("screen", "") and "Open question: who signs off the new date?" in first.get("screen", ""))
        check("notepad: the agent got the selection", first.get("selection") == NOTE_PICK,
              repr(first.get("selection", ""))[:200])
        frame = agent.frames[0] if agent.frames else {}
        check("notepad: the turn comes from Captain for Windows", frame.get("source") == "browser:windows"
              and str(frame.get("source_label", "")).startswith("Captain for Windows on ")
              and "What should I check here?" in frame.get("content", ""),
              json.dumps({k: frame.get(k) for k in ("source", "source_label")}))
        check("notepad: the panel followed the run to its answer", NOTE_PICK in (res.get("first_answer") or "")
              and (res.get("steps") or 0) >= 1, json.dumps({k: res.get(k) for k in ("first_answer", "steps", "events")},
                                                         ensure_ascii=False))
        check("notepad: the follow-up reached the agent and its answer came back",
              len(agent.frames) == 2 and FOLLOW in agent.frames[1].get("content", "")
              and res.get("answer") == FOLLOW_ANSWER and len(res.get("history") or []) == 1,
              json.dumps({k: res.get(k) for k in ("answer", "history", "error", "timeout")}, ensure_ascii=False))
        check("notepad: the panel's pictures were kept", len(res.get("shots") or []) >= 5, str(res.get("shots")))
        clips = sorted((TMP / "vfs" / "person" / "screen-clips").glob("*/clip.json"))
        record = json.loads(clips[0].read_text(encoding="utf-8")) if clips else {}
        check("notepad: the clip is kept as Windows's", record.get("os") == "windows"
              and record.get("bundle") == "Notepad.exe", json.dumps({k: record.get(k) for k in ("os", "bundle", "app")}))

        # ── 2. Edge: ask with "Improve", paste the answer back ──
        token = new_pat()
        token_id = await db.create_pat("person", hash_token(token), bc.TOKEN_PREFIXES["desktop"] + "Captain for Windows on the check")
        bc.note_os(str(token_id), "windows")
        edge = subprocess.Popen([str(EDGE), f"--user-data-dir={edge_profile}", "--no-first-run", "--no-default-browser-check",
                                 "--disable-sync", "--new-window", page_url], env=PERSON_ENV)
        check("edge: the check's page is open", until(lambda: windows_titled("Harbour trip plan"), 20))
        time.sleep(1.0)
        picked = {}
        for _ in range(10):
            picked = tool(exe, "--select-text", "msedge", "--title", "Harbour trip plan", "--text", PAGE_PICK)
            if picked.get("selected"):
                break
            time.sleep(0.5)
        check("edge: the note's sentence selected", picked.get("selected") is True and picked.get("in") == "field",
              json.dumps(picked))
        before = len(agent.frames)
        out = await run_app(exe, ["--selftest", "Fix the spelling", "--action", "rewrite", "--front", "msedge",
                                  "--title", "Harbour trip plan", "--point-center", "--paste", "--keep-clipboard",
                                  "--out", str(TMP / "shots-edge")], {**app_env, "CAPTAIN_FOR_WINDOWS_TOKEN": token})
        res = out[-1] if out else {}
        cap = res.get("captured") or {}
        check("edge: captured with the page's address and the selection",
              cap.get("app") == "Microsoft Edge" and cap.get("url") == page_url.rstrip("/")
              and cap.get("selection_chars") == len(PAGE_PICK), json.dumps(cap, ensure_ascii=False)[:600])
        got = agent.read[before] if len(agent.read) > before else {}
        screen = got.get("screen", "")
        check("edge: the agent got the page, its headings and its address",
              "## Harbour trip plan" in screen and "## Lunch" in screen and "fish market near the old lighthouse" in screen
              and f"- Address: {page_url.rstrip('/')}" in screen, screen[:500])
        check("edge: the agent got the selection", got.get("selection") == PAGE_PICK,
              repr(got.get("selection", ""))[:200])
        frame = agent.frames[before] if len(agent.frames) > before else {}
        check("edge: the turn asked to improve it", frame.get("source") == "browser:windows"
              and "Fix the spelling" in frame.get("content", ""), frame.get("content", "")[:300])
        check("edge: the answer came back", res.get("answer") == PAGE_FIXED,
              json.dumps({k: res.get(k) for k in ("answer", "error", "timeout", "send_error")}, ensure_ascii=False))
        after = tool(exe, "--read", "msedge", "--title", "Harbour trip plan")
        check("edge: pasted back over the selection", res.get("pasted") is True and PAGE_PICK not in
              json.dumps(after) and PAGE_FIXED in (res.get("after_paste") or ""),
              json.dumps({"pasted": res.get("pasted"), "after": (res.get("after_paste") or "")[-200:]}, ensure_ascii=False))
        hist = tool(exe, "--history-has", PAGE_FIXED)
        check("edge: the pasted answer isn't left in the clipboard's history (Win+V)", hist.get("found") is not True,
              json.dumps(hist))
        for hwnd in windows_titled("Harbour trip plan"):
            user32.PostMessageW(hwnd, 0x0010, 0, 0)   # Edge's done: WM_CLOSE
        until(lambda: not windows_titled("Harbour trip plan"), 10)

        # ── 3. Chrome: its page through UI Automation once woken ──
        if not CHROME.exists():
            print(json.dumps({"skipped": "chrome: not installed"}), flush=True)
        else:
            chrome = subprocess.Popen([str(CHROME), f"--user-data-dir={TMP / 'chrome-profile'}", "--no-first-run",
                                       "--no-default-browser-check", "--disable-sync", "--new-window", page_url + "#pick"],
                                      env=PERSON_ENV)
            check("chrome: the check's page is open", until(lambda: windows_titled("Harbour trip plan"), 20))
            time.sleep(1.5)
            before = len(agent.frames)
            out = await run_app(exe, ["--selftest", "What should I bring?", "--front", "chrome", "--title",
                                      "Harbour trip plan", "--point-center", "--out", str(TMP / "shots-chrome")],
                                {**app_env, "CAPTAIN_FOR_WINDOWS_TOKEN": token})
            res = out[-1] if out else {}
            cap = res.get("captured") or {}
            got = agent.read[before] if len(agent.read) > before else {}
            screen = got.get("screen", "")
            check("chrome: the page read through UI Automation, with its address and the selection",
                  cap.get("text_from") == "accessibility" and cap.get("selection_from") == "accessibility"
                  and str(cap.get("url", "")).startswith(page_url.rstrip("/")), json.dumps(cap, ensure_ascii=False)[:600])
            check("chrome: the agent got the page and its headings",
                  "## Lunch" in screen and "fish market near the old lighthouse" in screen, screen[:600])
            check("chrome: the agent got the selection", got.get("selection") == FERRY, repr(got.get("selection"))[:300])
            check("chrome: the answer came back", FERRY in (res.get("answer") or ""),
                  json.dumps({k: res.get(k) for k in ("answer", "error", "timeout")}, ensure_ascii=False))
            for hwnd in windows_titled("Harbour trip plan"):
                user32.PostMessageW(hwnd, 0x0010, 0, 0)   # WM_CLOSE
            try:
                chrome.wait(10)
            except subprocess.TimeoutExpired:
                chrome.kill()
            chrome = None

        # ── 4. An app that doesn't share: the fixture's drawn words, read off the screen, the selection copied ──
        state = TMP / "closed-state.json"
        closed = subprocess.Popen([str(FIXTURE), "--kind", "closed", "--state", str(state)], env=PERSON_ENV)
        check("closed: the fixture is open", until(lambda: windows_titled("Captain fixture (closed)"), 15))
        time.sleep(0.8)
        before_clip = clipboard_fingerprint()
        before = len(agent.frames)
        out = await run_app(exe, ["--selftest", "When is payment due?", "--front", f"pid:{closed.pid}",
                                  "--point-center", "--out", str(TMP / "shots-closed")],
                            {**app_env, "CAPTAIN_FOR_WINDOWS_TOKEN": token})
        res = out[-1] if out else {}
        cap = res.get("captured") or {}
        got = agent.read[before] if len(agent.read) > before else {}
        screen = got.get("screen", "")
        copies = json.loads(state.read_text(encoding="utf-8")).get("copies") if state.is_file() else None
        check("closed: read off the screen (OCR), the selection copied (Ctrl+C) once",
              cap.get("text_from") == "ocr" and cap.get("selection_from") == "copy" and copies == 1,
              json.dumps({"copies": copies, **cap}, ensure_ascii=False)[:600])
        check("closed: the agent got the words, and why they came from the picture",
              "penalty clause applies after 30 days" in screen and "OCR" in screen, screen[:600])
        check("closed: the agent got the selection", got.get("selection") == CLOSED_PICK, repr(got.get("selection"))[:300])
        check("closed: the answer came back", CLOSED_PICK in (res.get("answer") or ""),
              json.dumps({k: res.get(k) for k in ("answer", "error", "timeout")}, ensure_ascii=False))
        check("closed: the person's clipboard put back as it was", clipboard_fingerprint() == before_clip)
        # Put back at once, the copy is mostly gone before the history takes it ("not found"); when the history
        # took it, the app took it out again ("forgotten").
        hist = tool(exe, "--history-has", CLOSED_PICK)
        check("closed: the copy isn't left in the clipboard's history (Win+V)",
              res.get("clipboard_history") in ("forgotten", "not found", "off") and hist.get("found") is not True,
              json.dumps({"app": res.get("clipboard_history"), **hist}))
        for hwnd in windows_titled("Captain fixture (closed)"):
            user32.PostMessageW(hwnd, 0x0010, 0, 0)   # WM_CLOSE
        try:
            closed.wait(10)
        except subprocess.TimeoutExpired:
            closed.kill()
    finally:
        # Only this check's own: its Notepad tab (the person's other tabs stay), its Edge, its servers.
        if windows_titled(NOTE_NAME):
            closed = tool(exe, "--close-tab", "notepad", "--title", NOTE_NAME, "--tab", NOTE_NAME)
            if closed.get("tabs") == 0:
                # Classic Notepad: no tabs, the window is this check's file alone.
                for hwnd in windows_titled(f"{NOTE_NAME} - Notepad"):
                    user32.PostMessageW(hwnd, 0x0010, 0, 0)   # WM_CLOSE
                closed["closed"] = until(lambda: not windows_titled(NOTE_NAME), 5)
            check("notepad: the check's tab closed", closed.get("closed") is True, json.dumps(closed))
            if closed.get("closed") is True and not notepad_before:
                for hwnd in windows_titled(" - Notepad"):
                    user32.PostMessageW(hwnd, 0x0010, 0, 0)   # WM_CLOSE: Notepad keeps its tabs for next time
                check("notepad: closed again, as it wasn't open before", until(lambda: not windows_titled(" - Notepad"), 10))
        for browser in (edge, chrome):
            if browser is None:
                continue
            for hwnd in windows_titled("Harbour trip plan"):
                user32.PostMessageW(hwnd, 0x0010, 0, 0)   # WM_CLOSE
            try:
                browser.wait(10)
            except subprocess.TimeoutExpired:
                browser.kill()
        page_server.shutdown()
        await client.aclose()
        server.should_exit = True
        await server_task
        agent_server.close()
        await agent_server.wait_closed()
        await db.close()

    passed = sum(c["ok"] for c in CHECKS)
    print(json.dumps({"passed": passed, "failed": len(CHECKS) - passed,
                      "shots": [str(TMP / f"shots-{n}") for n in ("notepad", "edge", "chrome", "closed")]}))
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    exe = sys.argv[1] if len(sys.argv) > 1 else str(EXE_DEFAULT)
    try:
        code = asyncio.run(main(exe))
    finally:
        # The shots are kept for a look; the deck's data and Edge's profile go.
        for sub in ("fd-data", "vfs", "home", "edge-profile", "chrome-profile", "fd.db"):
            p = TMP / sub
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    sys.exit(code)
