"""A web page on the Mac goes to Captain for Chrome — with a real agent (hands plan H7c).

The agent is asked, in words, to do something in the web page inside the test
window. Its ``mac`` tool reaches the window through the real channel and the
real gate (the test window counts as a browser's here); the Mac answers that
the window is a web page, Flight Deck asks Captain for Chrome whether its
browser shows that address, and the agent gets the page in a tab of its own
and is told to go on with its ``browser`` tool.

Captain for Chrome is a stand-in on its own socket: it says its browser shows
the page, and plays that page (a button, a field, a tick box) for the browser
tool. So what this checks is the part a stand-in can't fake: that a model
reads the hand-over for what it is and goes on in the browser, without being
told to and without pressing anything through the Mac.

Done is decided by the stand-in page's own record (the button pressed once,
the field filled) and by the test window's (nothing in its page touched),
never by what the agent says.

    OPENAI_API_KEY=… E2E_MODEL=<model id> E2E_BASE_URL=<OpenAI-style base URL> \
      <repo>/.venv/bin/python captain-for-mac/checks/web_check.py <run folder> <debug binary>

Optional: E2E_TIMEOUT (seconds, default 300), E2E_CONTEXT. The test agent's
shell refuses every command. The screen must be unlocked.
"""
import argparse, asyncio, json, os, subprocess, sys, threading, time
from pathlib import Path

import websockets

from captain_claw.bench.deck_run import DeckClient, PrivateDeck, agent_config, compact_event

PAGE = "http://fixture.invalid:8123/"
TASK = ("On my Mac, in the app CaptainForMac (its window “Captain hands fixture”), there is a web page inside the "
        "window. In that page, press “Web press” once and put “hello web” into “Web input”.")


class Mac:
    """Captain for Mac's test mode, linked to the deck; its test window counts as a browser's."""

    def __init__(self, binary: str, deck_url: str, token: str) -> None:
        self.proc = subprocess.Popen(
            [binary, "--hands-link", "--as-browser", "-deckURL", deck_url, "--answers", "no,no,no"],
            env={**os.environ, "CAPTAIN_FOR_MAC_TOKEN": token, "CAPTAIN_FOR_MAC_NO_BROWSER": "1"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.state_path = ""
        self.asked: list[str] = []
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

    def fixture(self) -> dict:
        try:
            return json.loads(Path(self.state_path).read_text())
        except (OSError, ValueError):
            return {}

    def quit(self) -> None:
        try:
            self.proc.stdin.write("quit\n"); self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


class Chrome:
    """A stand-in for Captain for Chrome whose browser shows the test page, played as the extension words it."""

    ELEMENTS = {"ref_1": 'button "Web press"', "ref_2": 'textbox "Web input"', "ref_3": 'checkbox "Web tick"'}

    def __init__(self, url: str, token: str) -> None:
        self.url, self.token = url, token
        self.acts: list[str] = []
        self.pressed = 0
        self.input = ""
        self.focus = ""
        self.ws = None
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        self.ws = await websockets.connect(self.url, max_size=None)
        await self.ws.send(json.dumps({"type": "hello", "token": self.token, "browser": "Chrome on macOS",
                                       "version": "0.14.0", "stopped": [], "hands": True}))
        await self.ws.recv()
        self.task = asyncio.create_task(self._serve())

    def _tree(self) -> str:
        return (f"Fixture page — {PAGE}\n" + 'heading "Fixture page"\n'
                + "\n".join(f"{words} [{ref}]" + (f' value="{self.input}"' if ref == "ref_2" and self.input else "")
                            for ref, words in self.ELEMENTS.items()))

    def _which(self, args: dict) -> str:
        ref = str(args.get("ref") or "")
        if ref in self.ELEMENTS:
            return ref
        text = str(args.get("text") or args.get("query") or "").lower()
        return next((r for r, w in self.ELEMENTS.items() if text and text in w.lower()), "")

    def _answer(self, action: str, args: dict) -> dict:
        tabs = f"Your tabs (group “Agent”):\n- tab 7 (current): Fixture page — {PAGE}"
        if action == "take_page":
            return {"ok": True, "content": f"Opened in tab 7: Fixture page — {PAGE}", "data": {"here": True, "tab": 7, "opened": True}}
        if action in ("status", "tabs", "tab_select"):
            return {"ok": True, "content": tabs}
        if action == "release":
            return {"ok": True, "content": "Released."}
        if action == "read_page":
            return {"ok": True, "content": self._tree()}
        if action == "page_text":
            return {"ok": True, "content": f"# Fixture page\n{PAGE}\n\nWeb press\nWeb input\nWeb tick"}
        if action == "find":
            hit = self._which(args)
            return {"ok": True, "content": (f"1 match for “{args.get('query') or args.get('text')}”:\n{self.ELEMENTS[hit]} [{hit}]"
                                            if hit else "Nothing on the page matches that.")}
        if action == "click":
            hit = self._which(args)
            if not hit:
                return {"ok": False, "error": "Say which element: ref (from read_page or find)."}
            self.focus = hit
            if hit == "ref_1":
                self.pressed += 1
            return {"ok": True, "content": f"Clicked {self.ELEMENTS[hit]} [{hit}]."}
        if action == "form_input":
            hit = self._which(args)
            if hit != "ref_2":
                return {"ok": False, "error": "form_input needs the ref of a field (from read_page or find)."}
            self.input = str(args.get("value") if args.get("value") is not None else args.get("text") or "")
            return {"ok": True, "content": f"Filled {self.ELEMENTS[hit]} [{hit}]."}
        if action == "type":
            if self.focus != "ref_2":
                return {"ok": False, "error": "Nothing that takes text has the focus: click the field first, or use form_input with its ref."}
            self.input += str(args.get("text") or "")
            return {"ok": True, "content": f"Typed {len(str(args.get('text') or ''))} characters into {self.ELEMENTS['ref_2']} [ref_2]."}
        return {"ok": False, "error": f"“{action}” isn't something this stand-in page does. It does: read_page, find, click, "
                                      "form_input, type, page_text, tabs."}

    async def _serve(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "act":
                    continue
                self.acts.append(str(msg.get("action")))
                out = self._answer(str(msg.get("action")), msg.get("args") if isinstance(msg.get("args"), dict) else {})
                await self.ws.send(json.dumps({"type": "result", "id": msg["id"], **out}))
        except Exception:
            pass

    async def stop(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        if self.task:
            await asyncio.wait([self.task], timeout=2)


async def paired(client: DeckClient, kind: str, name: str) -> str:
    p = (await client.http.post("/fd/clip/pair", json={"kind": kind, "browser": name})).json()
    await client.http.post("/fd/browsers/pair", json={"code": p["code"], "approve": True})
    return (await client.http.get(f"/fd/clip/pair/{p['pair_id']}")).json().get("token", "")


async def main() -> int:
    if len(sys.argv) != 3 or not os.environ.get("E2E_MODEL") or not os.environ.get("E2E_BASE_URL"):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir, binary = Path(sys.argv[1]).resolve(), sys.argv[2]
    run_dir.mkdir(parents=True, exist_ok=True)
    timeout = float(os.environ.get("E2E_TIMEOUT", "300"))
    repo = str(Path(__file__).resolve().parents[2])
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (repo, os.environ.get("PYTHONPATH", "")) if p)
    args = argparse.Namespace(provider="openai", model=os.environ["E2E_MODEL"], base_url=os.environ["E2E_BASE_URL"],
                              archetype="", sandboxed_writes=False, max_iterations=0, lock=False, effort="", drive="",
                              max_context=int(os.environ.get("E2E_CONTEXT", "0")), max_output=0, vision="off")
    deck = PrivateDeck(run_dir, task_cap=timeout)
    client = mac = chrome = None
    slug = ""
    row: dict = {"done": False}
    try:
        await deck.start()
        client = DeckClient(deck.url)
        mac_token, chrome_token = await paired(client, "desktop", "Test Mac"), await paired(client, "browser", "Test Chrome")
        if not mac_token or not chrome_token:
            print("FAILED: the test Mac or the stand-in browser couldn't be paired with the private deck.", file=sys.stderr)
            return 1
        mac = Mac(binary, deck.url, mac_token)
        chrome = Chrome(deck.url.replace("http://", "ws://").rstrip("/") + "/fd/clip/hands/ws", chrome_token)
        await chrome.start()
        for _ in range(100):
            state = (await client.http.get("/fd/mac-hands/activity")).json()
            if state.get("state") == "connected" and mac.state_path and mac.fixture():
                break
            await asyncio.sleep(0.2)
        else:
            print("FAILED: the Mac app didn't connect.", file=sys.stderr)
            return 1
        before = mac.fixture().get("web") or {}
        workspace = run_dir / "work"; workspace.mkdir(parents=True, exist_ok=True)
        config = agent_config(args, workspace, "web-check")
        config["tools"] = ["mac", "browser", "read", "write"]
        config["env_vars"] = [*config.get("env_vars", []), {"key": "CLAW_TOOLS__SHELL__DENY_PATTERNS", "value": '["*"]'}]
        slug = (await client.spawn_agent(config))["slug"]
        info = await client.wait_agent(slug)
        t0 = time.monotonic()
        sent = await client.mcp("send_task", {"agent": slug, "task": TASK, "timeout_seconds": timeout})
        cursor, tools, answer = 0, [], ""
        while True:
            got = await client.mcp("get_result", {"task_id": sent["task_id"], "since": cursor})
            for event in got.get("events") or []:
                c = compact_event(event)
                if c["type"] == "monitor" and c.get("tool"):
                    tools.append(str(c["tool"]))
            cursor = int(got.get("next_cursor") or cursor)
            if got.get("done"):
                answer, row["status"] = str(got.get("result") or got.get("error") or ""), got.get("status")
                break
            if time.monotonic() - t0 > timeout + 20:
                await client.mcp("cancel_task", {"task_id": sent["task_id"]})
                row["status"] = "timed out"
                break
            await asyncio.sleep(1)
        row["seconds"] = round(time.monotonic() - t0, 1)
        row["tools"] = tools
        handed, order = False, []
        try:
            messages = await client.transcript(info)
            row["rounds"] = sum(1 for m in messages if m.get("role") == "assistant")
            (run_dir / "transcript.json").write_text(json.dumps(messages, indent=1, ensure_ascii=False, default=str))
            for m in messages:
                if m.get("role") != "tool":
                    continue
                name = str(m.get("tool_name") or m.get("name") or "")
                order.append(name)
                if name == "mac" and f"shows a web page: {PAGE}" in str(m.get("content") or ""):
                    handed = True
        except Exception:
            row["rounds"] = None
        await asyncio.sleep(0.6)
        after = mac.fixture().get("web") or {}
        row["tool_calls"] = order
        row["the_mac_handed_the_page_over"] = handed
        row["the_browser_tool_went_on"] = "browser" in order and order.index("browser") > (order.index("mac") if "mac" in order else -1)
        row["in_the_browser"] = {"pressed": chrome.pressed, "input": chrome.input, "acts": chrome.acts}
        row["on_the_mac"] = {"page_before": before, "page_after": after, "asked": len(mac.asked)}
        row["answer"] = answer[:400]
        row["done"] = bool(handed and row["the_browser_tool_went_on"] and chrome.pressed == 1 and chrome.input == "hello web"
                           and after == before and not mac.asked and row["status"] == "done")
    finally:
        if client is not None and slug:
            try: await client.stop_agent(slug)
            except Exception: pass
        if chrome is not None:
            await chrome.stop()
        if mac is not None:
            mac.quit()
        if client is not None:
            await client.close()
        deck.stop()      # also removes the model's key from the run folder
    (run_dir / "web_check.json").write_text(json.dumps(row, indent=1, ensure_ascii=False))
    print(json.dumps(row, indent=1, ensure_ascii=False))
    print("HANDED OVER AND DONE" if row["done"] else "NOT DONE")
    return 0 if row["done"] else 1


sys.exit(asyncio.run(main()))
