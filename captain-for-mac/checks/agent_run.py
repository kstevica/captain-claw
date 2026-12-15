"""One real agent working this Mac, end to end.

Starts a private Flight Deck (loopback, sign-in off, its own data folder and
HOME: nothing of the person's decks or ``~/.captain-claw`` is read or
written), connects Captain for Mac's test mode to it (``--hands-link``: the
real channel and the real gate, its own fixture window, a stand-in answering
the questions, nothing kept), spawns one agent on the model you name and hands
it a task. Prints each tool call as it happens, then the agent's answer and
the Mac's own record of what was done.

    OPENAI_API_KEY=… E2E_MODEL=<model id> E2E_BASE_URL=<OpenAI-style base URL> \
      <repo>/.venv/bin/python captain-for-mac/checks/agent_run.py <run folder> <debug binary> "<task>"

Run it from the repo's root (the deck and the agent run this checkout's code).
Optional: E2E_SHELL (default off: the test agent's shell refuses every
command, so the run shows what the `mac` tool does and no script of the
agent's own runs on this Mac; "on" for the agent's own shell), E2E_TOOLS (the
tools it is given on top of the ones every agent has; default mac,read,write;
"all" for a new agent's own list), E2E_ARCHETYPE (a store
agent's id, e.g. computer-user), E2E_ANSWERS
(the stand-in's answers in order: yes,no,none…), E2E_TIMEOUT (seconds),
E2E_CONTEXT (the model's context size), E2E_CANVAS (on: the fixture also opens
"Captain canvas", a window that shares nothing of what it shows). The model's key is read from the
environment and removed from the run folder when the run ends.

The screen must be unlocked for anything that works a window: a locked Mac
refuses, and the run then shows the agent being told so.
"""
import argparse, asyncio, json, os, subprocess, sys, time
from pathlib import Path

from captain_claw.bench.deck_run import DeckClient, PrivateDeck, agent_config, compact_event, _short


async def main() -> int:
    if len(sys.argv) != 4 or not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary, task = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    run_dir.mkdir(parents=True, exist_ok=True)
    workspace = run_dir / "workspace"; workspace.mkdir(exist_ok=True)
    args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                              archetype=os.environ.get("E2E_ARCHETYPE", ""), sandboxed_writes=False, max_iterations=0,
                              lock=False, effort="", drive="", max_context=int(os.environ.get("E2E_CONTEXT", "0")),
                              max_output=0, vision="off")
    timeout = float(os.environ.get("E2E_TIMEOUT", "600"))
    # The deck and its agents run this checkout's code, whatever is installed.
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")) if p)
    deck = PrivateDeck(run_dir, task_cap=timeout)
    app = None
    client = None
    slug = ""
    out: dict = {"events": []}
    try:
        await deck.start()
        client = DeckClient(deck.url)
        r = await client.http.get("/fd/mac-hands/activity")
        out["deck_has_mac_routes"] = r.status_code == 200
        p = (await client.http.post("/fd/clip/pair", json={"kind": "desktop", "browser": "Test Mac"})).json()
        ok = await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
        token = (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")
        out["paired"] = bool(token) and ok.status_code == 200
        canvas = ["--canvas"] if os.environ.get("E2E_CANVAS", "").lower() in ("1", "on", "yes") else []
        app = subprocess.Popen([binary, "--hands-link", *canvas, "-deckURL", deck.url, "--answers", os.environ.get("E2E_ANSWERS", "yes,yes,yes,yes")],
                               env={**os.environ, "CAPTAIN_FOR_MAC_TOKEN": token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"},
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        state = {}
        for _ in range(100):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected":
                break
            await asyncio.sleep(0.2)
        mac = (state.get("macs") or [{}])[0]
        out["mac"] = {"state": state.get("state"), "locked": mac.get("locked"), "version": mac.get("version")}
        config = agent_config(args, workspace, "mac-e2e")
        # A short tool list: none of the tools that drive a computer besides `mac`. (The tools
        # every agent has, the shell among them, come with any list.) E2E_TOOLS=all: a new agent's own.
        only = os.environ.get("E2E_TOOLS", "mac,read,write").strip()
        if only != "all":
            config["tools"] = [t.strip() for t in only.split(",") if t.strip()]
        # The shell refuses every command (its deny patterns are read first), so the run shows
        # what the `mac` tool does and no script of the agent's own runs on this Mac.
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
                break
            if time.monotonic() - t0 > timeout + 30:
                await client.mcp("cancel_task", {"task_id": sent["task_id"]})
                out["status"] = "timed out"
                break
            await asyncio.sleep(2)
        out["seconds"] = round(time.monotonic() - t0, 1)
        seen = (await client.http.get("/fd/mac-hands/activity", params={"recent": 30})).json()
        out["mac_record"] = [{k: a.get(k) for k in ("says", "ok", "code", "took_s")} for a in reversed(seen.get("recent") or [])]
        try:
            out["transcript_tools"] = [
                {"tool": m.get("tool_name") or m.get("name"), "result": _short(m.get("content"), 400)}
                for m in await client.transcript(info) if (m.get("role") == "tool")]
        except Exception as exc:
            out["transcript_tools"] = f"not read: {exc}"
        used: dict[str, int] = {}
        for line in out["events"]:
            used[str(line.get("tool"))] = used.get(str(line.get("tool")), 0) + 1
        out["tools_used"] = used
        out["mac_calls"] = used.get("mac", 0)
    finally:
        if client is not None:
            if slug:
                try: await client.stop_agent(slug)
                except Exception: pass
            await client.close()
        if app is not None:
            try:
                app.stdin.write(b"quit\n"); app.stdin.flush(); app.wait(timeout=5)
            except Exception:
                app.kill()
        deck.stop()      # also removes the model's key from the run folder
    (run_dir / "e2e.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("events", "transcript_tools")}, indent=1, ensure_ascii=False))
    if not out.get("mac_calls"):
        print("FAILED: the agent never used the `mac` tool.", file=sys.stderr)
        return 1
    return 0


sys.exit(asyncio.run(main()))
