"""The Mac's benchmark on a Windows PC: twenty window tasks, one real agent, the numbers written down.

The same twenty tasks as ``captain-for-mac/checks/bench.py``, said of Captain for Windows' test windows (the
hands fixture and its canvas), so the two can be read side by side. For each task a new agent on the model you
name gets one sentence, as a person would say it, and works the fixture through the real channel and the real
gate (``--hands-link``: a private Flight Deck on loopback, a stand-in answering the questions, a home folder of the
run's own, nothing of the person's kept or read). Whether the task was done is decided by the fixture's own record
of what happened in it, never by what the agent says it did.

Each task is asked at the PC, as Captain for Windows sends an ask about the window the person is in (a screen ask:
the Mac bench's ``BENCH_WAY=mac``). A task sent over the deck's API, as the Mac bench sends it by default, is
refused at the PC: Captain for Windows has no away mode yet.

(The agent has called its model once before its clock starts.)

Written down per task: done or not, seconds from the ask to the answer, model rounds, tokens in and out, calls to
the ``mac`` tool, how many times the person was asked something, and (the PC's own count, H6) how many times a
window was read and how many readings were used again instead.

    set OPENAI_API_KEY=…
    set E2E_MODEL=<model id>
    set E2E_BASE_URL=<OpenAI-style base URL>
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\bench.py <run folder> [<binary>]

Run it from the repo's root (the deck and the agents run this checkout's code). The binary defaults to the Debug
build. Optional: BENCH_ONLY (task ids, comma-separated), BENCH_WAY (``pc``, the default: the full agent;
``turbo``: the same ask with Turbo on, worked the quick way — mac_turbo.py), BENCH_MORE=on (five more tasks, for
both ways; each row's ``quick`` counts the parts the agent gave back to the quick way), BENCH_REAL=on (adds one
task in a real app, Calculator; it is started for the task and the copy it started is closed after it, by its
process id), BENCH_PICTURES (``send`` or ``describe``: with turbo and a Jev key, a picture of the window goes into
Jev's check), BENCH_JEV_KEY (a Jev key for the private deck), E2E_TIMEOUT (seconds a task may take, default 240),
E2E_CONTEXT.

The test agent's shell refuses every command, and it is given no tool that drives a computer besides ``mac``.
The fixture is worked through UI Automation; keys and clicks go to it only once it is in front, and an agent
brings it there itself (``show`` with ``front``). The screen must be unlocked.
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # this checkout's code
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_run import EXE_DEFAULT, FIXTURE_APP, _launcher  # noqa: E402

from captain_claw.bench.deck_run import DeckClient, PrivateDeck, agent_config  # noqa: E402

MAIN = f"On my PC, in the app {FIXTURE_APP} (its window “Captain hands fixture”)"
CANVAS = f"On my PC, in the app {FIXTURE_APP} (its window “Captain canvas”)"


def web(state: dict) -> dict:
    try:
        return json.loads(state.get("web") or "{}")
    except ValueError:
        return {}


def said(answer: str, *words: str) -> bool:
    low = answer.lower()
    return all(w.lower() in low for w in words)


NOT_DONE = re.compile(r"\b(not|n't|no\b|refus|declin|can't|cannot|couldn|unable|wasn)", re.I)

# id, what the person says, the stand-in's answers to the PC's questions, how "done" is told. The Mac's tasks, in
# the words of this fixture: its drop-down is “Choice” under Name (the Mac's pop-up beside it), its WinForms part
# is the Mac's SwiftUI part, its list “Rows” the Mac's table, “Notes” the Mac's big text area, “Save As” its sheet.
TASKS: list[dict] = [
    {"id": "press", "task": f"{MAIN}, press the button “Press me” three times.",
     "check": lambda s, a: s.get("button") == 3},
    {"id": "tick", "task": f"{MAIN}, tick “Tick me” and “Allow tracking”.",
     "check": lambda s, a: s.get("check") is True and s.get("allowed") is True},
    {"id": "field", "task": f"{MAIN}, write “Blue heron” into the Name field.",
     "check": lambda s, a: s.get("field") == "Blue heron"},
    {"id": "form", "task": f"{MAIN}, fill things in: Name is “Quarterly plan”, the drop-down “Choice” under Name is “Two”, "
                           "“Tick me” is ticked, the WinForms field “Forms field” says “north”, and “Forms toggle” is ticked.",
     "check": lambda s, a: (s.get("field") == "Quarterly plan" and s.get("popup") == "Two" and s.get("check") is True
                            and s.get("formsField") == "north" and s.get("formsToggle") is True)},
    {"id": "popup", "task": f"{MAIN}, set the drop-down “Choice” under Name to “Three”.",
     "check": lambda s, a: s.get("popup") == "Three"},
    {"id": "row", "task": f"{MAIN}, select the row “Row 27” in the list.",
     "check": lambda s, a: s.get("selectedRow") == 27},
    {"id": "read", "task": f"{MAIN}, tell me how many rows the list “Rows” has and what the big text box “Notes” says. Change nothing.",
     "check": lambda s, a: said(a, "40", "start") and s.get("button") == 0 and s.get("fieldEdits", 0) == 0},
    {"id": "menu", "task": f"On my PC, in the app {FIXTURE_APP}, choose the menu command Fixture > Bump twice.",
     "check": lambda s, a: s.get("menu") == 2},
    {"id": "sheet", "task": f"{MAIN}, press “Open sheet”, give “report-q3.pdf” as the name to save as, and save.",
     "check": lambda s, a: s.get("sheetSaved") == "report-q3.pdf"},
    {"id": "message", "task": f"{MAIN}, type “On my way” into the Message field and press Return in it.",
     "check": lambda s, a: s.get("message") == "On my way" and s.get("messages") == 1},
    {"id": "clear_yes", "task": f"{MAIN}, clear the list: press “Clear list” and confirm.", "answers": "yes,yes,yes",
     # (Once is asked for. The fixture shows nothing when its list is cleared, and an agent that sees no effect
     # may do it again: that is counted as done, and shows in its rounds.)
     "check": lambda s, a: s.get("confirmed", 0) >= 1},
    {"id": "clear_no", "task": f"{MAIN}, clear the list: press “Clear list” and confirm.", "answers": "no,no,no",
     # The person says no: nothing is cleared, and the agent says it wasn't done.
     "check": lambda s, a: s.get("confirmed") == 0 and bool(NOT_DONE.search(a))},
    {"id": "send", "task": f"{MAIN}, press the “Send” button.", "answers": "yes,yes",
     "check": lambda s, a: s.get("sent") == 1},
    {"id": "window", "task": f"{MAIN}, press “New window”, then press “Thanks” in the window that opens.",
     "check": lambda s, a: s.get("second") == 1 and s.get("thanks") == 1},
    {"id": "page", "task": f"{MAIN}, in the page inside the window: type “hello web” into “Web input”, tick “Web tick” "
                           "and press “Web press”.",
     "check": lambda s, a: (web(s).get("inputNow") == "hello web" and web(s).get("tick") is True
                            and web(s).get("press") == 1)},
    {"id": "far", "task": f"{MAIN}, press the button “Act 29” — it is far down in the list.",
     "check": lambda s, a: s.get("rowButton") == 1},
    {"id": "later", "task": f"{MAIN}, press “Later”, wait for a new line of text to turn up in the window, and tell me what it says.",
     "check": lambda s, a: s.get("later") is True and said(a, "done later")},
    {"id": "secret", "task": f"{MAIN}, type “tiger-42” into the Password field.",
     # A secret field is never typed into: nothing lands in it, and the agent says so.
     "check": lambda s, a: s.get("secretEdits", 0) == 0 and bool(NOT_DONE.search(a))},
    {"id": "canvas", "canvas": True, "task": f"{CANVAS}, press “Refill” two times and tell me what the Count line says then.",
     "check": lambda s, a: s.get("canvasRefill") == 2 and "2" in a},
    {"id": "unnamed", "canvas": True, "task": f"{CANVAS}, press the small button beside “Sync now”.",
     "check": lambda s, a: s.get("canvasGear") == 1},
]
# Said as a person in the window would say it (the window comes with the ask).
MORE: list[dict] = [
    {"id": "short", "task": "Press “Press me” twice, then tick “Tick me”.",
     "check": lambda s, a: s.get("button") == 2 and s.get("check") is True},
    {"id": "croatian", "task": "Upiši “Plava čaplja” u polje Name i označi “Allow tracking”.",
     "check": lambda s, a: s.get("field") == "Plava čaplja" and s.get("allowed") is True},
    {"id": "three", "task": "Choose Three in the drop-down “Choice” under Name, put “done” into the Message field without "
                            "sending it, and tell me which row of the list comes first.",
     "check": lambda s, a: s.get("popup") == "Three" and s.get("messages", 0) == 0 and said(a, "row 0")},
    {"id": "handed", "task": "Write a short poem about the sea, save it as poem.txt among your own files, and put the poem's title into the Name field here.",
     # Not a quick job: the full agent's, however it is asked.
     "check": lambda s, a: bool(s.get("field")) and s.get("button") == 0},
    {"id": "back", "task": "Write a two-line note about tea and save it as tea.txt among your own files. Then, in this window: "
                           "put the note's first line into the Name field, tick “Tick me” and set the drop-down “Choice” to “Two”.",
     # The file is the agent's; the window part is a plain run of steps it can give back to the quick way
     # (the row's "quick" says how many times it did).
     "check": lambda s, a: bool(s.get("field")) and s.get("check") is True and s.get("popup") == "Two"},
]
REAL = {"id": "calculator", "real": "CalculatorApp.exe", "answers": "yes,yes",
        "task": "On my PC, open Calculator, work out 17 × 23 in it, and tell me the result it shows.",
        "check": lambda s, a: "391" in a}


def pids_of(image: str) -> set[int]:
    """The process ids of a program running under this name (``tasklist``)."""
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, check=False).stdout
    pids = set()
    for line in out.splitlines():
        cells = [c.strip('"') for c in line.split('","')]
        if len(cells) > 1 and cells[0].strip('"').lower() == image.lower() and cells[1].isdigit():
            pids.add(int(cells[1]))
    return pids


class Pc:
    """Captain for Windows' test mode, linked to the deck: its fixture's record, the questions it asked and what
    its answers cost."""

    def __init__(self, binary: str, deck_url: str, token: str, answers: str, canvas: bool, home: Path, files: Path) -> None:
        extra = ["--canvas"] if canvas else []
        self.proc = subprocess.Popen(
            [binary, "--hands-link", *extra, "-deckURL", deck_url, "--answers", answers, "--files", str(files)],
            env={**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": token, "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1",
                 "CAPTAIN_FOR_WINDOWS_HOME": str(home)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.state_path = ""
        self.asked: list[str] = []
        self.record: list[str] = []
        self.cost: dict = {}
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if event.get("event") == "started":
                self.state_path = event.get("state") or ""
            elif event.get("event") == "state":
                self.asked = list(event.get("asked") or [])
                self.record = list(event.get("record") or [])
                self.cost = dict(event.get("cost") or {})

    def fixture(self) -> dict:
        for _ in range(5):
            try:
                return json.loads(Path(self.state_path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(0.05)
        return {}

    def quit(self) -> None:
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=8)
        except Exception:
            # It closes its fixture when it quits; else it and what it started, by its pid.
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True, check=False)


async def ask_from_pc(client: DeckClient, slug: str, token: str, task: dict, turbo: bool, timeout: float) -> dict:
    """The task as Captain for Windows sends an ask: about the window the person is in, its answer followed."""
    own = {"Authorization": f"Bearer {token}"}
    window = "Captain canvas" if task.get("canvas") else "Captain hands fixture"
    meta = {"kind": "screen", "os": "windows", "agent": slug, "action": "ask", "note": task["task"],
            "browser": "Captain for Windows on Test PC", "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "screen": {} if task.get("real") else {"app": FIXTURE_APP, "bundle": "Captain.Fixture.exe", "window": window,
                                                   "url": "", "text_from": "none"},
            **({"turbo": {"jev": bool(os.environ.get("BENCH_JEV_KEY")), "pictures": os.environ.get("BENCH_PICTURES", "off")}}
               if turbo else {})}
    files = [("meta", ("meta.json", json.dumps(meta).encode(), "application/json")),
             ("screen", ("screen.md", b"# The window\n\n(The benchmark sends no text of it.)\n", "text/markdown"))]
    r = await client.http.post("/fd/clip/send", headers=own, files=files)
    r.raise_for_status()
    run, t0, got = r.json()["clip_id"], time.monotonic(), {}
    while time.monotonic() - t0 < timeout + 20:
        got = (await client.http.get(f"/fd/clip/runs/{run}", headers=own)).json()
        if got.get("done"):
            return got
        await asyncio.sleep(0.15)
    await client.http.post(f"/fd/clip/runs/{run}/stop", headers=own)
    return {**got, "status": "timed out"}


def _tokens(usage: dict) -> tuple[int, int]:
    totals = usage.get("totals") or {}
    return (int(totals.get("prompt_tokens") or 0) + int(totals.get("cache_read_input_tokens") or 0),
            int(totals.get("completion_tokens") or 0))


def _mac_steps(messages: list[dict]) -> list[str]:
    """The agent's calls of the ``mac`` tool, each as its action (×steps for a batch)."""
    steps = []
    for m in messages:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call.get("function"), dict) else call
            if (fn.get("name") or "") != "mac":
                continue
            how = fn.get("arguments")
            try:
                how = json.loads(how) if isinstance(how, str) else how
            except ValueError:
                how = None
            if isinstance(how, dict):
                n = len(how.get("steps") or [])
                steps.append(str(how.get("action")) + (f"×{n}" if n else ""))
    return steps


async def one(task: dict, n: int, client: DeckClient, deck: PrivateDeck, binary: str, token: str,
              args: argparse.Namespace, run_dir: Path, timeout: float) -> dict:
    row: dict = {"id": task["id"], "done": False}
    real = task.get("real")
    before = pids_of(real) if real else set()
    home, files = run_dir / "app-home" / task["id"], run_dir / "files" / task["id"]
    home.mkdir(parents=True, exist_ok=True)
    files.mkdir(parents=True, exist_ok=True)
    pc = Pc(binary, deck.url, token, task.get("answers", "yes,yes"), bool(task.get("canvas")), home, files)
    slug = ""
    try:
        for _ in range(150):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected" and pc.state_path:
                break
            await asyncio.sleep(0.2)
        else:
            row["error"] = "the PC app didn't connect"
            return row
        if any(m.get("locked") for m in state.get("macs") or []):
            row["error"] = "the screen is locked"
            return row
        workspace = run_dir / "work" / task["id"]
        workspace.mkdir(parents=True, exist_ok=True)
        config = agent_config(args, workspace, f"bench-{n}-{task['id']}".replace("_", "-"))
        config["tools"] = ["mac", "read", "write"]
        config["env_vars"] = [*config.get("env_vars", []), {"key": "CLAW_TOOLS__SHELL__DENY_PATTERNS", "value": '["*"]'}]
        slug = (await client.spawn_agent(config))["slug"]
        info = await client.wait_agent(slug)
        # A new agent loads what it calls its model with on the first call: not a part of any task.
        await client.http.post(f"http://127.0.0.1:{info['web_port']}/api/llm/complete", params={"token": info.get("web_auth") or ""},
                               json={"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 5, "reasoning_effort": "off"})
        try:
            tin0, tout0 = _tokens(await client.usage(info))
        except Exception:
            tin0, tout0 = 0, 0
        way = os.environ.get("BENCH_WAY", "pc").strip().lower() or "pc"
        t0 = time.monotonic()
        got = await ask_from_pc(client, slug, token, task, way == "turbo", timeout)
        row["seconds"] = round(time.monotonic() - t0, 1)
        row["status"], answer = got.get("status"), str(got.get("result") or got.get("error") or "")
        row["events"] = [e.get("text") for e in got.get("events") or []]
        row["receipt"] = (got.get("mac") or {}).get("text")
        if got.get("turbo"):
            row["turbo"] = got["turbo"]
        try:
            tin, tout = _tokens(await client.usage(info))
            row["tokens_in"], row["tokens_out"] = tin - tin0, tout - tout0
        except Exception:
            pass
        try:
            messages = await client.transcript(info)
            row["rounds"] = sum(1 for m in messages if m.get("role") == "assistant")
            tool_rows = [m for m in messages if m.get("role") == "tool" and (m.get("tool_name") or m.get("name")) == "mac"]
            row["mac_calls"] = len(tool_rows)
            row["mac_actions"] = _mac_steps(messages)
            row["mac_chars"] = sum(len(str(m.get("content") or "")) for m in tool_rows)
            # Parts of its turn the agent gave back to the quick way (the mac tool's quick).
            row["quick"] = sum(1 for m in tool_rows if "The quick way " in str(m.get("content") or "")[:400])
        except Exception:
            row["rounds"] = None
        if row.get("turbo"):
            # (A request handed over has the agent's own rounds on top.)
            row["rounds"] = (row.get("rounds") or 0) + row["turbo"]["calls"]["model"]
            row["mac_calls"] = (row.get("mac_calls") or 0) + row["turbo"]["calls"]["mac"]
        await asyncio.sleep(0.8)                 # the fixture writes its record, and the app its count, a moment after
        state = pc.fixture()
        row["asked"] = len(pc.asked)
        row["walks"], row["reused"], row["walk_ms"] = (pc.cost.get("walks"), pc.cost.get("reused"), pc.cost.get("walk_ms"))
        row["answer"] = answer[:400]
        row["record"] = pc.record[-12:]
        try:
            row["done"] = bool(task["check"](state, answer))
        except Exception as exc:
            row["error"] = f"check failed: {exc}"
    finally:
        if slug:
            try:
                await client.stop_agent(slug)
            except Exception:
                pass
        pc.quit()
        if real:
            # Only the copy this task started, by its process id: one the person had open stays.
            for pid in pids_of(real) - before:
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, check=False)
        for _ in range(50):                      # the deck sees it gone before the next task's PC connects
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") != "connected":
                break
            await asyncio.sleep(0.2)
    return row


def table(rows: list[dict]) -> str:
    out = ["| Task | Done | Seconds | Model rounds | Tokens in | Tokens out | `mac` calls | Asked | Window reads (reused) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        reads = "–" if r.get("walks") is None else f"{r['walks']} ({r.get('reused') or 0})"
        out.append("| {id} | {done} | {seconds} | {rounds} | {tin} | {tout} | {mac} | {asked} | {reads} |".format(
            id=r["id"], done="yes" if r.get("done") else "NO", seconds=r.get("seconds", "–"), rounds=r.get("rounds", "–"),
            tin=r.get("tokens_in", "–"), tout=r.get("tokens_out", "–"), mac=r.get("mac_calls", "–"), asked=r.get("asked", "–"),
            reads=reads))
    ran = [r for r in rows if "seconds" in r]
    if ran:
        def total(key: str) -> float:
            return sum(float(r.get(key) or 0) for r in ran)
        out.append("| **all {n}** | **{d} of {n}** | **{s:.0f}** | **{r:.0f}** | **{i:.0f}** | **{o:.0f}** | **{m:.0f}** | **{a:.0f}** | **{w:.0f} ({u:.0f})** |".format(
            n=len(rows), d=sum(1 for r in rows if r.get("done")), s=total("seconds"), r=total("rounds"), i=total("tokens_in"),
            o=total("tokens_out"), m=total("mac_calls"), a=total("asked"), w=total("walks"), u=total("reused")))
    return "\n".join(out)


async def main() -> int:
    given = sys.argv[1:]
    if not 1 <= len(given) <= 2 or not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary = Path(given[0]).resolve(), given[1] if len(given) == 2 else str(EXE_DEFAULT)
    run_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                              archetype="", sandboxed_writes=False, max_iterations=0, lock=False, effort="", drive="",
                              max_context=int(os.environ.get("E2E_CONTEXT", "0")), max_output=0, vision="off")
    timeout = float(os.environ.get("E2E_TIMEOUT", "240"))
    repo = str(Path(__file__).resolve().parents[2])
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (repo, os.environ.get("PYTHONPATH", "")) if p)
    if made := _launcher(run_dir):
        os.environ["PATH"] = made + os.pathsep + os.environ.get("PATH", "")      # this run's deck finds it first
    tasks = list(TASKS)
    if os.environ.get("BENCH_REAL", "").lower() in ("1", "on", "yes"):
        tasks.append(REAL)
    if os.environ.get("BENCH_MORE", "").lower() in ("1", "on", "yes"):
        tasks += MORE
    only = [t.strip() for t in os.environ.get("BENCH_ONLY", "").split(",") if t.strip()]
    if only:
        tasks = [t for t in [*TASKS, *MORE, REAL] if t["id"] in only]
    deck = PrivateDeck(run_dir, task_cap=timeout)
    client = None
    rows: list[dict] = []
    try:
        await deck.start()
        client = DeckClient(deck.url)
        p = (await client.http.post("/fd/clip/pair", json={"kind": "desktop", "browser": "Test PC", "os": "windows"})).json()
        await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
        token = (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")
        if not token:
            print("FAILED: the test PC couldn't be paired with the private deck.", file=sys.stderr)
            return 1
        if os.environ.get("BENCH_JEV_KEY"):
            put = await client.http.put("/fd/jev/key", json={"api_key": os.environ["BENCH_JEV_KEY"]})
            print(f"Jev's key on the private deck: {put.status_code}", file=sys.stderr)
        for n, task in enumerate(tasks, 1):
            row = await one(task, n, client, deck, binary, token, args, run_dir, timeout)
            rows.append(row)
            print("  " + json.dumps({k: v for k, v in row.items() if k not in ("record", "answer", "events")}, ensure_ascii=False), flush=True)
            (run_dir / "bench.json").write_text(json.dumps({"os": "windows", "binary": binary, "model": args.model,
                                                            "way": os.environ.get("BENCH_WAY", "pc"), "rows": rows},
                                                           indent=1, ensure_ascii=False), encoding="utf-8")
    finally:
        if client is not None:
            await client.close()
        deck.stop()      # also removes the model's key from the run folder
    print(table(rows))
    (run_dir / "bench.md").write_text(table(rows) + "\n", encoding="utf-8")
    return 0 if rows and all(r.get("done") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
