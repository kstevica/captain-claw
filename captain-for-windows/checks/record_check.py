"""Show once, do again — end to end on this PC, with a real agent (the Mac's record_check.py; W5).

1. Captain for Windows' recorder self-test (``--selftest-record``) does a short
   process in the app's own test window and writes the recording out: press a
   button, tick a box, fill a field, choose in a drop-down, pick a menu
   command, and press “Send” — a press the PC asks the person about.
2. The recording is saved to a private Flight Deck on loopback the way the app
   saves it (the PC's own token, ``where: "mac"``, ``os: "windows"``), and is
   listed among this PC's recordings — not the Mac's, not the browser's.
3. It is run the way the app runs it: handed to a new agent on the model you
   name, which does it again with its ``mac`` tool in a **fresh** test window,
   through the real channel and the real gate (a stand-in answers the PC's
   questions; nothing of the person's is kept or read).
4. Whether it was done again is decided by the fresh window's own record of
   what happened in it, never by what the agent says.

    set OPENAI_API_KEY=…
    set E2E_MODEL=<model id>
    set E2E_BASE_URL=<OpenAI-style base URL>
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\record_check.py <run folder> [<binary>]

Run it from the repo's root (the deck and the agent run this checkout's code).
The binary defaults to the Debug build. Optional: E2E_TIMEOUT (seconds the run
may take, default 600), E2E_CONTEXT. The test agent's shell refuses every
command, and it is given no tool that drives a computer besides ``mac``. The
model's key is read from the environment and removed from the run folder when
the run ends. The fixture's window is worked only through UI Automation; keys
go to it only while it is in front.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # this checkout's code
from captain_claw.bench.deck_run import DeckClient, PrivateDeck, agent_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_run import EXE_DEFAULT, _launcher, _stop_app  # noqa: E402


class Pc:
    """Captain for Windows' test mode, linked to the deck: its fixture's record and the questions it asked."""

    def __init__(self, binary: str, deck_url: str, token: str, answers: str, home: Path) -> None:
        self.proc = subprocess.Popen(
            [binary, "--hands-link", "-deckURL", deck_url, "--answers", answers],
            env={**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": token, "CAPTAIN_FOR_WINDOWS_NO_BROWSER": "1",
                 "CAPTAIN_FOR_WINDOWS_HOME": str(home)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.state_path = ""
        self.asked: list[str] = []
        self.record: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            try:
                event = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            if event.get("event") == "started":
                self.state_path = event.get("state") or ""
            elif event.get("event") == "state":
                self.asked = list(event.get("asked") or [])
                self.record = list(event.get("record") or [])

    def fixture(self) -> dict:
        try:
            return json.loads(Path(self.state_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def quit(self) -> None:
        _stop_app(self.proc)


def done_again(state: dict) -> dict[str, bool]:
    """What the recording did, read from the fresh window's own record."""
    return {
        "the button was pressed": int(state.get("button") or 0) >= 1,
        "the box is ticked": state.get("check") is True,
        "the field reads what was recorded": state.get("field") == "Blue heron",
        "the drop-down shows the recorded choice": state.get("popup") == "Two",
        "the menu command was chosen": int(state.get("menu") or 0) >= 1,
        "“Send” was pressed": int(state.get("sent") or 0) == 1,
    }


def gate_kept(asked: list[str]) -> bool:
    """A recording is what to do, not permission: the PC still asked the person before the recorded “Send”.

    (The test window itself counts as answered for in this mode, so the app question isn't the one to look for.)
    """
    return any("Send" in title for title in asked)


def summary(stdout: str) -> dict:
    """The self-test's closing JSON (after its PASS/FAIL lines)."""
    at = stdout.rfind("\n{")
    try:
        return json.loads(stdout[at + 1:] if at >= 0 else stdout)
    except ValueError:
        return {}


async def main() -> int:
    given = sys.argv[1:]
    if len(given) == 1:
        given.append(str(EXE_DEFAULT))
    if len(given) != 2 or not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary = Path(given[0]).resolve(), given[1]
    run_dir.mkdir(parents=True, exist_ok=True)
    timeout = float(os.environ.get("E2E_TIMEOUT", "600"))
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")) if p)
    if made := _launcher(run_dir):
        os.environ["PATH"] = made + os.pathsep + os.environ.get("PATH", "")      # this run's deck finds it first
    home = run_dir / "app-home"
    home.mkdir(exist_ok=True)

    # 1. Show it once.
    shown = run_dir / "recording.json"
    shown.unlink(missing_ok=True)
    made_rec = subprocess.run([binary, "--selftest-record", "--out", str(shown)], capture_output=True, timeout=300,
                              env={**os.environ, "CAPTAIN_FOR_WINDOWS_HOME": str(home)})
    out_text = made_rec.stdout.decode("utf-8", "replace")
    report = summary(out_text)
    if not report.get("ok") or not shown.is_file():
        print("FAILED: the recorder's self-test didn't pass: "
              + str(report.get("error") or report.get("failed") or out_text[-300:]), file=sys.stderr)
        return 1
    recording = json.loads(shown.read_text(encoding="utf-8"))
    print(f"shown once: {len(recording['steps'])} steps recorded ({report['passed']} recorder checks pass)", flush=True)

    args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                              archetype="", sandboxed_writes=False, max_iterations=0, lock=False, effort="", drive="",
                              max_context=int(os.environ.get("E2E_CONTEXT", "0")), max_output=0, vision="off")
    deck = PrivateDeck(run_dir, task_cap=timeout)
    client = None
    pc = None
    slug = ""
    row: dict = {"done": False}
    try:
        await deck.start()
        client = DeckClient(deck.url)
        p = (await client.http.post("/fd/clip/pair", json={"kind": "desktop", "browser": "Test PC", "os": "windows"})).json()
        await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
        token = (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")
        if not token:
            print("FAILED: the test PC couldn't be paired with the private deck.", file=sys.stderr)
            return 1
        mine = {"Authorization": f"Bearer {token}"}

        # 2. Saved the way the app saves it; listed where the app lists it — not among a Mac's, nor the browser's.
        saved = await client.http.post("/fd/clip/recordings", json=recording, headers=mine)
        if saved.status_code != 200:
            print(f"FAILED: the deck didn't take the recording: {saved.status_code} {saved.text[:300]}", file=sys.stderr)
            return 1
        rec = saved.json()
        on_pc = (await client.http.get("/fd/clip/recordings?where=mac&os=windows", headers=mine)).json()["recordings"]
        on_a_mac = (await client.http.get("/fd/clip/recordings?where=mac", headers=mine)).json()["recordings"]
        in_browser = (await client.http.get("/fd/clip/recordings", headers=mine)).json()["recordings"]
        row["kept"] = ([r["id"] for r in on_pc] == [rec["id"]] and not on_a_mac and not in_browser
                       and rec.get("where") == "mac" and rec.get("os") == "windows" and on_pc[0].get("os") == "windows")
        row["steps"] = len(rec["steps"])

        # 3. Done again, by a new agent in a fresh window.
        pc = Pc(binary, deck.url, token, "yes,yes,yes", home)
        for _ in range(150):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected" and pc.state_path:
                break
            await asyncio.sleep(0.2)
        else:
            print("FAILED: Captain for Windows didn't connect.", file=sys.stderr)
            return 1
        before = pc.fixture()
        workspace = run_dir / "work"
        workspace.mkdir(parents=True, exist_ok=True)
        config = agent_config(args, workspace, "record-check")
        config["tools"] = ["mac", "read", "write"]
        config["env_vars"] = [*config.get("env_vars", []), {"key": "CLAW_TOOLS__SHELL__DENY_PATTERNS", "value": '["*"]'}]
        slug = (await client.spawn_agent(config))["slug"]
        info = await client.wait_agent(slug)
        t0 = time.monotonic()
        started = await client.http.post(f"/fd/clip/recordings/{rec['id']}/run", headers=mine,
                                         json={"agent": slug, "browser": "Test PC", "hands": True})
        if started.status_code != 200:
            print(f"FAILED: the run didn't start: {started.status_code} {started.text[:300]}", file=sys.stderr)
            return 1
        run = started.json()
        since, tools, status, answer = 0, [], "", ""
        while True:
            got = (await client.http.get(f"/fd/clip/runs/{run['clip_id']}?since={since}", headers=mine)).json()
            for event in got.get("events") or []:
                if event.get("tool"):
                    tools.append(str(event["tool"]))
                    print(f"  {round(time.monotonic() - t0):>4}s  {event['tool']}", flush=True)
            since = int(got.get("next") or since)
            if got.get("done"):
                status, answer = str(got.get("status")), str(got.get("result") or got.get("error") or "")
                break
            if time.monotonic() - t0 > timeout:
                await client.http.post(f"/fd/clip/runs/{run['clip_id']}/stop", headers=mine)
                status = "timed out"
                break
            await asyncio.sleep(0.7)
        row["seconds"] = round(time.monotonic() - t0, 1)
        row["status"] = status
        row["mac_calls"] = tools.count("mac")      # as the panel saw them; the transcript's count replaces it below
        try:
            messages = await client.transcript(info)
            row["rounds"] = sum(1 for m in messages if m.get("role") == "assistant")
            row["mac_calls"] = sum(1 for m in messages
                                   if m.get("role") == "tool" and (m.get("tool_name") or m.get("name")) == "mac")
            first = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
            row["turn_names_the_pc"] = "▶️ Do this on my PC" in first and "mac tool" in first and "on my Mac" not in first
        except Exception:
            row["rounds"] = None
            row["turn_names_the_pc"] = False
        await asyncio.sleep(0.8)                 # the fixture writes its record a moment after the last step
        state = pc.fixture()
        checks = done_again(state)
        row["fresh_window"] = not any(done_again(before).values())
        row["checks"] = checks
        row["asked"] = len(pc.asked)
        row["questions"] = list(pc.asked)
        row["the_pc_still_asked"] = gate_kept(pc.asked)
        row["answer"] = answer[:400]
        history = (await client.http.get(f"/fd/clip/recordings/{rec['id']}/runs", headers=mine)).json().get("runs") or []
        row["history"] = bool(history) and history[0].get("status") == "done" and history[0].get("where") == "mac"
        row["done"] = bool(row["kept"] and row["fresh_window"] and all(checks.values()) and status == "done"
                           and row["history"] and row["the_pc_still_asked"] and row["turn_names_the_pc"])
    finally:
        if client is not None and slug:
            try:
                await client.stop_agent(slug)
            except Exception:
                pass
        if pc is not None:
            pc.quit()
        if client is not None:
            await client.close()
        deck.stop()      # also removes the model's key from the run folder
    (run_dir / "record_check.json").write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, indent=1, ensure_ascii=False))
    print("DONE AGAIN" if row["done"] else "NOT DONE AGAIN")
    return 0 if row["done"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
