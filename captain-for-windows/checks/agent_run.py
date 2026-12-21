"""One real agent working this PC, end to end.

Starts a private Flight Deck (loopback, sign-in off, its own data folder,
HOME and USERPROFILE: nothing of the person's decks or ``~/.captain-claw`` is
read or written), connects Captain for Windows' test mode to it
(``--hands-link``: the real channel and the real gate, its own fixture window,
a stand-in answering the questions, its own home folder), spawns one agent on
the model you name and hands it a task. Prints each tool call as it happens,
then the agent's answer and the PC's own record of what was done.

    set OPENAI_API_KEY=…
    set E2E_MODEL=<model id>
    set E2E_BASE_URL=<OpenAI-style base URL>
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\agent_run.py <run folder> [<binary>] "<task>"

Run it from the repo's root (the deck and the agent run this checkout's code).
The binary defaults to the Debug build. Optional: E2E_SHELL (default off: the
test agent's shell refuses every command, so the run shows what the `mac` tool
does and no script of the agent's own runs on this PC; "on" for the agent's own
shell), E2E_TOOLS (the tools it is given on top of the ones every agent has;
default mac,read,write; "all" for a new agent's own list), E2E_ARCHETYPE (a
store agent's id, e.g. computer-user), E2E_ANSWERS (the stand-in's answers in
order: yes,no,none…), E2E_TIMEOUT (seconds), E2E_CONTEXT (the model's context
size), E2E_VIA (default "ask": the task goes as a screen ask from the PC, a turn
at the computer; "api": over the deck's API as the Mac's check sends it, which
Captain for Windows refuses until it has away mode), E2E_CONNECT_ONLY (1: start the deck, pair and connect the PC, then stop —
no agent and no model). The model's key is read from the environment and
removed from the run folder when the run ends.

The fixture's window is worked only through UI Automation; keys go to it only
while it is in front.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # this checkout's code
from captain_claw.bench.deck_run import DeckClient, PrivateDeck, _short, agent_config, compact_event  # noqa: E402

EXE_DEFAULT = (Path(__file__).resolve().parents[1] / "src" / "CaptainForWindows" / "bin" / "Debug"
               / "net10.0-windows10.0.22621.0" / "CaptainForWindows.exe")


def _launcher(run_dir: Path) -> str:
    """The deck starts each agent as `captain-claw-web.exe`: the one beside its Python, else the first on PATH. A
    venv that runs this checkout without installing it has none beside its Python, and PATH may hold another
    Python's, without this venv's packages (a real run: no lxml there, and the agent never started). So the run
    makes one for this Python in its own folder, with pip's launcher maker from whichever Python has pip, and puts
    that folder first on PATH for its deck. Nothing is installed anywhere. The folder, or "" when none is needed."""
    if os.name != "nt" or (Path(sys.executable).parent / "captain-claw-web.exe").is_file():
        return ""
    out = run_dir / "bin"
    out.mkdir(exist_ok=True)
    make = ("import sys; from pip._vendor.distlib.scripts import ScriptMaker; m = ScriptMaker(None, sys.argv[1]); "
            "m.executable = sys.argv[2]; m.variants = {''}; m.make('captain-claw-web = captain_claw.web_server:main')")
    for maker in ([sys.executable], ["py", "-3"], ["python"]):
        try:
            subprocess.run([*maker, "-c", make, str(out), sys.executable], capture_output=True, timeout=60, check=True)
        except (OSError, subprocess.SubprocessError):
            continue
        if (out / "captain-claw-web.exe").is_file():
            return str(out)
    raise SystemExit("No Python with pip here to make captain-claw-web.exe for this venv's Python.")


def _stop_app(app: subprocess.Popen) -> None:
    """The app quits by its own word (its fixture with it); else it and what it started, by its pid."""
    try:
        app.stdin.write(b"quit\n")
        app.stdin.flush()
        app.wait(timeout=8)
    except Exception:
        subprocess.run(["taskkill", "/PID", str(app.pid), "/T", "/F"], capture_output=True, check=False)


FIXTURE_APP, FIXTURE_TITLE = "Captain.Fixture", "Captain hands fixture"


async def _as_an_ask(client: DeckClient, token: str, slug: str, task: str, timeout: float, t0: float, out: dict) -> None:
    """The task as the person asks it at the PC: a screen ask from Captain for Windows about the fixture's window,
    a turn at the computer (``browser:windows``). Followed as the app's panel follows it."""
    pc = {"Authorization": f"Bearer {token}"}
    meta = {"kind": "screen", "os": "windows", "agent": slug, "action": "auto", "note": task,
            "browser": "Captain for Windows on Test PC", "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "screen": {"app": FIXTURE_APP, "bundle": "Captain.Fixture.exe", "window": FIXTURE_TITLE, "url": "",
                       "text_from": "accessibility"}}
    files = [("meta", ("meta.json", json.dumps(meta).encode(), "application/json")),
             ("screen", ("screen.md", f"# {FIXTURE_TITLE}\n".encode(), "application/octet-stream"))]
    r = await client.http.post("/fd/clip/send", headers=pc, files=files)
    r.raise_for_status()
    clip = r.json()["clip_id"]
    out["via"] = "a screen ask from the PC"
    since = 0
    while True:
        got = (await client.http.get(f"/fd/clip/runs/{clip}", params={"since": since}, headers=pc)).json()
        for event in got.get("events") or []:
            line = {"t": round(time.monotonic() - t0, 1), "kind": event.get("kind"), "text": _short(event.get("text"), 220)}
            out["events"].append(line)
            print("  event", json.dumps(line, ensure_ascii=False), flush=True)
        since = int(got.get("next") or since)
        if got.get("done"):
            out["status"] = got.get("status")
            out["answer"] = str(got.get("result") or got.get("error") or "")
            if got.get("mac"):
                out["receipt"] = got["mac"]
            return
        if time.monotonic() - t0 > timeout + 30:
            await client.http.post(f"/fd/clip/runs/{clip}/stop", headers=pc)
            out["status"] = "timed out"
            return
        await asyncio.sleep(2)


async def _over_the_api(client: DeckClient, slug: str, task: str, timeout: float, t0: float, out: dict) -> None:
    """The task over the deck's API (MCP), as the Mac's check sends it. Captain for Windows has no away mode yet,
    so such a turn, which didn't start at the PC, is refused there: this shows the refusal."""
    out["via"] = "the deck's API"
    sent = await client.mcp("send_task", {"agent": slug, "task": task, "timeout_seconds": timeout})
    cursor = 0
    while True:
        got = await client.mcp("get_result", {"task_id": sent["task_id"], "since": cursor})
        for event in got.get("events") or []:
            c = compact_event(event)
            if c["type"] == "monitor":
                line = {"t": round(time.monotonic() - t0, 1), "tool": c.get("tool"), "args": _short(c.get("arguments"), 220)}
                out["events"].append(line)
                print("  tool", json.dumps(line, ensure_ascii=False), flush=True)
        cursor = int(got.get("next_cursor") or cursor)
        if got.get("done"):
            out["status"] = got.get("status")
            out["answer"] = str(got.get("result") or got.get("error") or "")
            out["usage"] = got.get("usage")
            return
        if time.monotonic() - t0 > timeout + 30:
            await client.mcp("cancel_task", {"task_id": sent["task_id"]})
            out["status"] = "timed out"
            return
        await asyncio.sleep(2)


async def main() -> int:
    connect_only = os.environ.get("E2E_CONNECT_ONLY", "").lower() in ("1", "on", "yes", "true")
    given = sys.argv[1:]
    if len(given) == 2:
        given = [given[0], str(EXE_DEFAULT), given[1]]
    if len(given) != 3 or (not connect_only and (not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"))):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary, task = Path(given[0]).resolve(), given[1], given[2]
    run_dir.mkdir(parents=True, exist_ok=True)
    workspace = run_dir / "workspace"
    workspace.mkdir(exist_ok=True)
    timeout = float(os.environ.get("E2E_TIMEOUT", "600"))
    # The deck and its agents run this checkout's code, whatever is installed.
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")) if p)
    if not connect_only and (made := _launcher(run_dir)):
        os.environ["PATH"] = made + os.pathsep + os.environ.get("PATH", "")      # this run's deck finds it first
    deck = PrivateDeck(run_dir, task_cap=timeout)
    app = None
    client = None
    slug = ""
    out: dict = {"events": []}
    try:
        await deck.start()
        client = DeckClient(deck.url)
        r = await client.http.get("/fd/mac-hands/activity")
        out["deck_has_hands_routes"] = r.status_code == 200
        p = (await client.http.post("/fd/clip/pair", json={"kind": "desktop", "browser": "Test PC", "os": "windows"})).json()
        ok = await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
        token = (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")
        out["paired"] = bool(token) and ok.status_code == 200
        home = run_dir / "app-home"
        home.mkdir(exist_ok=True)
        log = open(run_dir / "app.log", "ab")
        app = subprocess.Popen([binary, "--hands-link", "-deckURL", deck.url, "--answers", os.environ.get("E2E_ANSWERS", "yes,yes,yes,yes")],
                               env={**os.environ, "CAPTAIN_FOR_WINDOWS_TOKEN": token, "CAPTAIN_FOR_WINDOWS_HOME": str(home)},
                               stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        state = {}
        for _ in range(100):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected":
                break
            await asyncio.sleep(0.2)
        pc = (state.get("macs") or [{}])[0]
        out["pc"] = {"state": state.get("state"), "os": pc.get("os"), "locked": pc.get("locked"), "version": pc.get("version")}
        if connect_only:
            return 0 if out["pc"]["state"] == "connected" and out["pc"]["os"] == "windows" else 1
        args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                                  archetype=os.environ.get("E2E_ARCHETYPE", ""), sandboxed_writes=False, max_iterations=0,
                                  lock=False, effort="", drive="", max_context=int(os.environ.get("E2E_CONTEXT", "0")),
                                  max_output=0, vision="off")
        config = agent_config(args, workspace, "pc-e2e")
        # A short tool list: none of the tools that drive a computer besides `mac`. (The tools
        # every agent has, the shell among them, come with any list.) E2E_TOOLS=all: a new agent's own.
        only = os.environ.get("E2E_TOOLS", "mac,read,write").strip()
        if only != "all":
            config["tools"] = [t.strip() for t in only.split(",") if t.strip()]
        # The shell refuses every command (its deny patterns are read first), so the run shows
        # what the `mac` tool does and no script of the agent's own runs on this PC.
        shell_on = os.environ.get("E2E_SHELL", "off").strip().lower() in ("on", "1", "true", "yes")
        if not shell_on:
            config["env_vars"] = [*config.get("env_vars", []),
                                  {"key": "CLAW_TOOLS__SHELL__DENY_PATTERNS", "value": '["*"]'}]
        out["shell"] = "the agent's own" if shell_on else "refuses every command"
        spawned = await client.spawn_agent(config)
        slug = spawned["slug"]
        info = await client.wait_agent(slug)
        out["agent"] = {"slug": slug, "provider": info.get("provider"), "model": info.get("model")}
        t0 = time.monotonic()
        if os.environ.get("E2E_VIA", "ask").strip().lower() != "api":
            await _as_an_ask(client, token, slug, task, timeout, t0, out)
        else:
            await _over_the_api(client, slug, task, timeout, t0, out)
        out["seconds"] = round(time.monotonic() - t0, 1)
        seen = (await client.http.get("/fd/mac-hands/activity", params={"recent": 30})).json()
        out["pc_record"] = [{k: a.get(k) for k in ("says", "ok", "code", "took_s")} for a in reversed(seen.get("recent") or [])]
        try:
            out["transcript_tools"] = [
                {"tool": m.get("tool_name") or m.get("name"), "result": _short(m.get("content"), 400)}
                for m in await client.transcript(info) if (m.get("role") == "tool")]
        except Exception as exc:
            out["transcript_tools"] = f"not read: {exc}"
        used: dict[str, int] = {}
        tools = [line.get("tool") for line in out["events"] if line.get("tool")]
        if not tools and isinstance(out.get("transcript_tools"), list):
            tools = [t.get("tool") for t in out["transcript_tools"]]      # an ask's run tells no tool calls
        for name in tools:
            used[str(name)] = used.get(str(name), 0) + 1
        out["tools_used"] = used
        out["mac_calls"] = used.get("mac", 0)
    finally:
        if client is not None:
            if slug:
                try:
                    await client.stop_agent(slug)
                except Exception:
                    pass
            await client.close()
        if app is not None:
            _stop_app(app)
        deck.stop()      # also removes the model's key from the run folder
        (run_dir / "e2e.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k not in ("events", "transcript_tools")}, indent=1, ensure_ascii=False))
    if not out.get("mac_calls"):
        print("FAILED: the agent never used the `mac` tool.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
