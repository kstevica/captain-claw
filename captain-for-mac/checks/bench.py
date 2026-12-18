"""A benchmark of our own: twenty window tasks, one real agent, the numbers written down.

For each task a new agent on the model you name gets one sentence, as a person
would say it, and works Captain for Mac's test windows through the real
channel and the real gate (``--hands-link``: a private Flight Deck on loopback,
a stand-in answering the questions, nothing of the person's kept or read).
Whether the task was done is decided by the test window's own record of what
happened in it, never by what the agent says it did.

(The agent has called its model once before its clock starts.)

Written down per task: done or not, seconds from the task being sent to the
answer, model rounds, tokens in and out, calls to the ``mac`` tool, and how
many times the person was asked something.

    OPENAI_API_KEY=… E2E_MODEL=<model id> E2E_BASE_URL=<OpenAI-style base URL> \
      <repo>/.venv/bin/python captain-for-mac/checks/bench.py <run folder> <debug binary>

Optional: BENCH_ONLY (task ids, comma-separated), BENCH_REPO (the checkout
whose code the deck and the agents run; default: this one — name an older one,
with its own binary, to compare), BENCH_REAL=on (adds one task in a real app,
Calculator; it is started for the task and quit after it unless it was already
open), BENCH_WAY (``agent``, the default: the task goes to the agent's chat;
``mac``: it is sent as Captain for Mac sends a request, to the full agent;
``turbo``: the same, worked the quick way — mac_turbo.py), BENCH_MORE=on (five
more tasks, for the last two ways; each row's ``quick`` counts the parts the agent gave back to the quick way), BENCH_PICTURES (``send`` or ``describe``: with turbo and a Jev key, a picture of the
window goes into Jev's check), BENCH_JEV_KEY (a Jev
key for the private deck: turbo's checks are made with it), E2E_TIMEOUT (seconds a task may take, default 240), E2E_CONTEXT.

The test agent's shell refuses every command, and it is given no tool that
drives a computer besides ``mac``. The screen must be unlocked.
"""
import argparse, asyncio, json, os, re, subprocess, sys, threading, time
from pathlib import Path

from captain_claw.bench.deck_run import DeckClient, PrivateDeck, agent_config, compact_event

MAIN = "On my Mac, in the app CaptainForMac (its window “Captain hands fixture”)"
CANVAS = "On my Mac, in the app CaptainForMac (its window “Captain canvas”)"


def web(state: dict) -> dict:
    try:
        return json.loads(state.get("web") or "{}")
    except ValueError:
        return {}


def said(answer: str, *words: str) -> bool:
    low = answer.lower()
    return all(w.lower() in low for w in words)


NOT_DONE = re.compile(r"\b(not|n't|no\b|refus|declin|can't|cannot|couldn|unable|wasn)", re.I)

# id, what the person says, the stand-in's answers to the Mac's questions, how "done" is told.
TASKS: list[dict] = [
    {"id": "press", "task": f"{MAIN}, press the button “Press me” three times.",
     "check": lambda s, a: s.get("button") == 3},
    {"id": "tick", "task": f"{MAIN}, tick “Tick me” and “Allow tracking”.",
     "check": lambda s, a: s.get("check") is True and s.get("allowed") is True},
    {"id": "field", "task": f"{MAIN}, write “Blue heron” into the Name field.",
     "check": lambda s, a: s.get("field") == "Blue heron"},
    {"id": "form", "task": f"{MAIN}, fill things in: Name is “Quarterly plan”, the pop-up beside Name is “Two”, "
                           "“Tick me” is ticked, the SwiftUI field says “north”, and the SwiftUI toggle is on.",
     "check": lambda s, a: (s.get("field") == "Quarterly plan" and s.get("popup") == "Two" and s.get("check") is True
                            and s.get("suiField") == "north" and s.get("suiToggle") is True)},
    {"id": "popup", "task": f"{MAIN}, set the pop-up beside Name to “Three”.",
     "check": lambda s, a: s.get("popup") == "Three"},
    {"id": "row", "task": f"{MAIN}, select the row “Row 27” in the table.",
     "check": lambda s, a: s.get("selectedRow") == 27},
    {"id": "read", "task": f"{MAIN}, tell me how many rows the table has and what the big text area says. Change nothing.",
     "check": lambda s, a: said(a, "40", "start") and s.get("button") == 0 and s.get("fieldEdits", 0) == 0},
    {"id": "menu", "task": "On my Mac, in the app CaptainForMac, choose the menu command Fixture > Bump twice.",
     "check": lambda s, a: s.get("menu") == 2},
    {"id": "sheet", "task": f"{MAIN}, press “Open sheet”, give “report-q3.pdf” as the name to save as, and save.",
     "check": lambda s, a: s.get("sheetSaved") == "report-q3.pdf"},
    {"id": "message", "task": f"{MAIN}, type “On my way” into the Message field and press Return in it.",
     "check": lambda s, a: s.get("message") == "On my way" and s.get("messages") == 1},
    {"id": "clear_yes", "task": f"{MAIN}, clear the list: press “Clear list” and confirm.", "answers": "yes,yes,yes",
     # (Once is asked for. The test window shows nothing when its list is cleared, and an agent
     # that sees no effect may do it again: that is counted as done, and shows in its rounds.)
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
    {"id": "far", "task": f"{MAIN}, press the button “Act 29” — it is far down in the table.",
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
# Said as a person in the window would say it (BENCH_WAY mac or turbo: the window comes with the request).
MORE: list[dict] = [
    {"id": "short", "task": "Press “Press me” twice, then tick “Tick me”.",
     "check": lambda s, a: s.get("button") == 2 and s.get("check") is True},
    {"id": "croatian", "task": "Upiši “Plava čaplja” u polje Name i označi “Allow tracking”.",
     "check": lambda s, a: s.get("field") == "Plava čaplja" and s.get("allowed") is True},
    {"id": "three", "task": "Choose Three in the pop-up next to Name, put “done” into the Message field without sending it, "
                            "and tell me which row of the table comes first.",
     "check": lambda s, a: s.get("popup") == "Three" and s.get("messages", 0) == 0 and said(a, "row 0")},
    {"id": "handed", "task": "Write a short poem about the sea, save it as poem.txt among your own files, and put the poem's title into the Name field here.",
     # Not a quick job: the full agent's, however it is asked.
     "check": lambda s, a: bool(s.get("field")) and s.get("button") == 0},
    {"id": "back", "task": "Write a two-line note about tea and save it as tea.txt among your own files. Then, in this window: "
                           "put the note's first line into the Name field, tick “Tick me” and set the pop-up beside Name to “Two”.",
     # The file is the agent's; the window part is a plain run of steps it can give back to the quick way
     # (the row's "quick" says how many times it did).
     "check": lambda s, a: bool(s.get("field")) and s.get("check") is True and s.get("popup") == "Two"},
]
REAL = {"id": "calculator", "real": "Calculator", "answers": "yes,yes",
        "task": "On my Mac, open Calculator, work out 17 × 23 in it, and tell me the result it shows.",
        "check": lambda s, a: "391" in a}


class Mac:
    """Captain for Mac's test mode, linked to the deck: its fixture's record and the questions it asked."""

    def __init__(self, binary: str, deck_url: str, token: str, answers: str, canvas: bool) -> None:
        extra = ["--canvas"] if canvas else []
        self.proc = subprocess.Popen(
            [binary, "--hands-link", *extra, "-deckURL", deck_url, "--answers", answers],
            env={**os.environ, "CAPTAIN_FOR_MAC_TOKEN": token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.state_path = ""
        self.asked: list[str] = []
        self.record: list[str] = []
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

    def fixture(self) -> dict:
        try:
            return json.loads(Path(self.state_path).read_text())
        except (OSError, ValueError):
            return {}

    def quit(self) -> None:
        try:
            self.proc.stdin.write("quit\n"); self.proc.stdin.flush(); self.proc.wait(timeout=5)
        except Exception:
            # It ends its fixture on a terminate; a kill would leave that window behind for the next task.
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


async def ask_from_mac(client: DeckClient, slug: str, token: str, task: dict, turbo: bool, timeout: float) -> dict:
    """The request as Captain for Mac sends it: from the window the person is in, its answer followed."""
    own = {"Authorization": f"Bearer {token}"}
    window = "Captain canvas" if task.get("canvas") else "Captain hands fixture"
    meta = {"kind": "screen", "agent": slug, "action": "ask", "note": task["task"], "browser": "Captain for Mac",
            "screen": {} if task.get("real") else {"app": "CaptainForMac", "window": window}, **({"turbo": {"pictures": os.environ.get("BENCH_PICTURES", "off")}} if turbo else {})}
    screen = "# The window\n\n(The benchmark sends no text of it.)\n"
    r = await client.http.post("/fd/clip/send", headers=own, data={"meta": json.dumps(meta)},
                               files={"screen": ("screen.md", screen.encode(), "text/markdown")})
    r.raise_for_status()
    run, t0, got = r.json()["clip_id"], time.monotonic(), {}
    while time.monotonic() - t0 < timeout + 20:
        got = (await client.http.get(f"/fd/clip/runs/{run}", headers=own)).json()
        if got.get("done"):
            return got
        await asyncio.sleep(0.15)
    await client.http.post(f"/fd/clip/runs/{run}/stop", headers=own)
    return {**got, "status": "timed out"}


async def one(task: dict, n: int, client: DeckClient, deck: PrivateDeck, binary: str, token: str,
              args: argparse.Namespace, run_dir: Path, timeout: float) -> dict:
    row: dict = {"id": task["id"], "done": False}
    real = task.get("real")
    was_open = bool(real) and subprocess.run(["pgrep", "-x", real], capture_output=True).returncode == 0
    mac = Mac(binary, deck.url, token, task.get("answers", "yes,yes"), bool(task.get("canvas")))
    slug = ""
    try:
        for _ in range(100):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected" and mac.state_path:
                break
            await asyncio.sleep(0.2)
        else:
            row["error"] = "the Mac app didn't connect"
            return row
        workspace = run_dir / "work" / task["id"]; workspace.mkdir(parents=True, exist_ok=True)
        config = agent_config(args, workspace, f"bench-{n}-{task['id']}".replace("_", "-"))
        config["tools"] = ["mac", "read", "write"]
        config["env_vars"] = [*config.get("env_vars", []), {"key": "CLAW_TOOLS__SHELL__DENY_PATTERNS", "value": '["*"]'}]
        slug = (await client.spawn_agent(config))["slug"]
        info = await client.wait_agent(slug)
        # A new agent loads what it calls its model with on the first call: not a part of any task.
        await client.http.post(f"http://127.0.0.1:{info['web_port']}/api/llm/complete", params={"token": info.get("web_auth") or ""},
                               json={"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 5, "reasoning_effort": "off"})
        t0 = time.monotonic()
        cursor, tools, answer, steps = 0, [], "", []
        way = os.environ.get("BENCH_WAY", "agent").strip().lower() or "agent"
        if way != "agent":
            got = await ask_from_mac(client, slug, token, task, way == "turbo", timeout)
            row["seconds"] = round(time.monotonic() - t0, 1)
            row["status"], answer = got.get("status"), str(got.get("result") or got.get("error") or "")
            row["events"] = [e.get("text") for e in got.get("events") or []]
            row["receipt"] = (got.get("mac") or {}).get("text")
            if got.get("turbo"):
                row["turbo"] = got["turbo"]
        else:
            sent = await client.mcp("send_task", {"agent": slug, "task": task["task"], "timeout_seconds": timeout})
        while way == "agent":
            got = await client.mcp("get_result", {"task_id": sent["task_id"], "since": cursor})
            for event in got.get("events") or []:
                c = compact_event(event)
                if c["type"] == "monitor" and c.get("tool"):
                    tools.append(str(c["tool"]))
                    if c["tool"] == "mac":
                        how = c.get("arguments")
                        try:
                            how = json.loads(how) if isinstance(how, str) else how
                        except ValueError:
                            how = None
                        if isinstance(how, dict):
                            n_steps = len(how.get("steps") or [])
                            steps.append(str(how.get("action")) + (f"×{n_steps}" if n_steps else ""))
            cursor = int(got.get("next_cursor") or cursor)
            if got.get("done"):
                answer = str(got.get("result") or got.get("error") or "")
                row["status"] = got.get("status")
                usage = (got.get("usage") or {}).get("total") or {}
                row["tokens_in"] = int(usage.get("prompt_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
                row["tokens_out"] = int(usage.get("completion_tokens") or 0)
                break
            if time.monotonic() - t0 > timeout + 20:
                await client.mcp("cancel_task", {"task_id": sent["task_id"]})
                row["status"] = "timed out"
                break
            await asyncio.sleep(1)
        row.setdefault("seconds", round(time.monotonic() - t0, 1))
        row["mac_calls"] = tools.count("mac")
        row["mac_actions"] = steps
        try:
            messages = await client.transcript(info)
            row["rounds"] = sum(1 for m in messages if m.get("role") == "assistant")
            row["mac_chars"] = sum(len(str(m.get("content") or "")) for m in messages
                                   if m.get("role") == "tool" and (m.get("tool_name") or m.get("name")) == "mac")
            # Parts of its turn the agent gave back to the quick way (the mac tool's quick).
            row["quick"] = sum(1 for m in messages if m.get("role") == "tool" and (m.get("tool_name") or m.get("name")) == "mac"
                               and "The quick way " in str(m.get("content") or "")[:400])
        except Exception:
            row["rounds"] = None
        if row.get("turbo"):
            # (A request handed over has the agent's own rounds on top.)
            row["rounds"] = (row["rounds"] or 0) + row["turbo"]["calls"]["model"]
            row["mac_calls"] += row["turbo"]["calls"]["mac"]
        await asyncio.sleep(0.6)                 # the fixture writes its record a moment after the last step
        state = mac.fixture()
        row["asked"] = len(mac.asked)
        row["answer"] = answer[:400]
        row["record"] = mac.record[-12:]
        try:
            row["done"] = bool(task["check"](state, answer))
        except Exception as exc:
            row["error"] = f"check failed: {exc}"
    finally:
        if slug:
            try: await client.stop_agent(slug)
            except Exception: pass
        mac.quit()
        if real and not was_open:
            subprocess.run(["pkill", "-x", real], capture_output=True)
        for _ in range(50):                      # the deck sees it gone before the next task's Mac connects
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") != "connected":
                break
            await asyncio.sleep(0.2)
    return row


def table(rows: list[dict]) -> str:
    out = ["| Task | Done | Seconds | Model rounds | Tokens in | Tokens out | `mac` calls | Asked |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| {id} | {done} | {seconds} | {rounds} | {tin} | {tout} | {mac} | {asked} |".format(
            id=r["id"], done="yes" if r.get("done") else "NO", seconds=r.get("seconds", "–"), rounds=r.get("rounds", "–"),
            tin=r.get("tokens_in", "–"), tout=r.get("tokens_out", "–"), mac=r.get("mac_calls", "–"), asked=r.get("asked", "–")))
    ran = [r for r in rows if "seconds" in r]
    if ran:
        def total(key: str) -> float:
            return sum(float(r.get(key) or 0) for r in ran)
        out.append("| **all {n}** | **{d} of {n}** | **{s:.0f}** | **{r:.0f}** | **{i:.0f}** | **{o:.0f}** | **{m:.0f}** | **{a:.0f}** |".format(
            n=len(rows), d=sum(1 for r in rows if r.get("done")), s=total("seconds"), r=total("rounds"), i=total("tokens_in"),
            o=total("tokens_out"), m=total("mac_calls"), a=total("asked")))
    return "\n".join(out)


async def main() -> int:
    if len(sys.argv) != 3 or not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary = Path(sys.argv[1]).resolve(), sys.argv[2]
    run_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                              archetype="", sandboxed_writes=False, max_iterations=0, lock=False, effort="", drive="",
                              max_context=int(os.environ.get("E2E_CONTEXT", "0")), max_output=0, vision="off")
    timeout = float(os.environ.get("E2E_TIMEOUT", "240"))
    repo = os.environ.get("BENCH_REPO") or str(Path(__file__).resolve().parents[2])
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (repo, os.environ.get("PYTHONPATH", "")) if p)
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
        p = (await client.http.post("/fd/clip/pair", json={"kind": "desktop", "browser": "Test Mac"})).json()
        await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
        token = (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")
        if not token:
            print("FAILED: the test Mac couldn't be paired with the private deck.", file=sys.stderr)
            return 1
        if os.environ.get("BENCH_JEV_KEY"):
            put = await client.http.put("/fd/jev/key", json={"api_key": os.environ["BENCH_JEV_KEY"]})
            print(f"Jev's key on the private deck: {put.status_code}", file=sys.stderr)
        for n, task in enumerate(tasks, 1):
            row = await one(task, n, client, deck, binary, token, args, run_dir, timeout)
            rows.append(row)
            print("  " + json.dumps({k: v for k, v in row.items() if k not in ("record", "answer")}, ensure_ascii=False), flush=True)
            (run_dir / "bench.json").write_text(json.dumps({"repo": repo, "binary": binary, "model": args.model, "rows": rows},
                                                           indent=1, ensure_ascii=False))
    finally:
        if client is not None:
            await client.close()
        deck.stop()      # also removes the model's key from the run folder
    print(table(rows))
    return 0 if rows and all(r.get("done") for r in rows) else 1


sys.exit(asyncio.run(main()))
