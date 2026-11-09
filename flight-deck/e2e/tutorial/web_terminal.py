"""A real shell in a browser page, so Chapter 2's terminal is recorded like any scene.

    python web_terminal.py <port> <home> [<bin>]

One page with xterm.js (from flight-deck/node_modules) and one bash session in
<home>/captain, with HOME=<home> and the prompt "lena@northwind:~/captain$", so
no real path or user name shows. <bin> goes first on PATH (a `python3` 3.11+).
Anything else the take needs travels in the environment this is started with
(PIP_FIND_LINKS, PIP_CACHE_DIR): it's passed to the shell, never typed.

There's one session, and it outlives the page: the deck it starts keeps running
for the next take. Ctrl-C stops the server and the shell with it.

TERM_REDACT="from=>to;from=>to" swaps text on its way to the screen, the way an
edit would blur it: the deck's start-up lines name this machine (its host
allowlist), and that name can carry a person's.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import pty
import signal
import struct
import sys
import termios
from pathlib import Path

from aiohttp import WSMsgType, web

HERE = Path(__file__).resolve().parent
XTERM = HERE.parents[2] / "flight-deck" / "node_modules" / "@xterm" / "xterm"

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>lena@northwind: ~/captain</title>
<link rel="stylesheet" href="/xterm.css">
<style>
  html, body { margin: 0; height: 100%; background: #1b1d22; }
  .win { position: absolute; inset: 40px 60px; border-radius: 12px; overflow: hidden; background: #0f1115;
         box-shadow: 0 30px 80px rgba(0,0,0,.55); border: 1px solid #2a2d35; display: flex; flex-direction: column; }
  .bar { height: 38px; display: flex; align-items: center; gap: 8px; padding: 0 14px; background: #1f2229;
         border-bottom: 1px solid #2a2d35; font: 13px -apple-system, system-ui, sans-serif; color: #9aa1ad; }
  .dot { width: 12px; height: 12px; border-radius: 50%; }
  .title { flex: 1; text-align: center; margin-right: 52px; }
  #term { flex: 1; padding: 14px 18px; }
</style></head>
<body><div class="win">
  <div class="bar"><span class="dot" style="background:#ff5f57"></span><span class="dot" style="background:#febc2e"></span>
    <span class="dot" style="background:#28c840"></span><span class="title">lena@northwind: ~/captain</span></div>
  <div id="term"></div></div>
<script src="/xterm.js"></script>
<script>
  const term = new Terminal({ fontSize: 21, lineHeight: 1.2, cursorBlink: true, scrollback: 5000,
    fontFamily: 'Menlo, "SF Mono", monospace',
    theme: { background: '#0f1115', foreground: '#d8dee9', cursor: '#d8dee9', green: '#8fcf7a', brightBlack: '#6b7280' } })
  const el = document.getElementById('term')
  term.open(el)
  let cols = 110, rows = 30
  try {  // fill the window: xterm's own cell size (an internal, so with a fallback)
    const cell = term._core._renderService.dimensions.css.cell
    cols = Math.floor((el.clientWidth - 36) / cell.width); rows = Math.floor((el.clientHeight - 28) / cell.height)
  } catch (e) { /* keep 110 x 30 */ }
  term.resize(cols, rows)
  const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/pty')
  ws.binaryType = 'arraybuffer'
  ws.onopen = () => ws.send(JSON.stringify({ resize: [cols, rows] }))
  ws.onmessage = (e) => term.write(typeof e.data === 'string' ? e.data : new Uint8Array(e.data))
  term.onData((d) => ws.send(JSON.stringify({ input: d })))
  term.focus()
  // For the rig: what the screen shows, to wait on.
  window.termText = () => { const b = term.buffer.active, out = []
    for (let i = 0; i < b.length; i++) out.push(b.getLine(i).translateToString(true)); return out.join('\\n') }
</script></body></html>
"""


class Shell:
    def __init__(self, home: Path, bindir: str) -> None:
        work = home / "captain"
        work.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k.startswith(("PIP_", "LANG", "LC_"))}
        env.update(HOME=str(home), USER="lena", TERM="xterm-256color", BASH_SILENCE_DEPRECATION_WARNING="1",
                   PATH=":".join(p for p in (bindir, "/opt/homebrew/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin") if p),
                   PS1=r"\[\e[32m\]lena@northwind\[\e[0m\]:\[\e[34m\]\w\[\e[0m\]\$ ")
        self.pid, self.fd = pty.fork()
        if self.pid == 0:  # the child: bash with no rc files, so the prompt is ours
            os.chdir(work)
            os.execve("/bin/bash", ["bash", "--noprofile", "--norc", "-i"], env)
        self.clients: set[web.WebSocketResponse] = set()
        self.backlog = bytearray()
        pairs = [p.split("=>", 1) for p in os.environ.get("TERM_REDACT", "").split(";") if "=>" in p]
        # Longest first, so "name.local" is swapped before "name".
        self.swaps = sorted(((a.encode(), b.encode()) for a, b in pairs if a), key=lambda x: -len(x[0]))
        self.carry = b""
        asyncio.get_running_loop().add_reader(self.fd, self._read)

    def _read(self) -> None:
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            data = b""
        if not data:
            asyncio.get_running_loop().remove_reader(self.fd)
            return
        data = self._redact(data)
        if not data:
            return
        self.backlog += data
        del self.backlog[:-200_000]
        for ws in list(self.clients):
            asyncio.ensure_future(ws.send_bytes(data))

    def _redact(self, data: bytes) -> bytes:
        if not self.swaps:
            return data
        data = self.carry + data
        for old, new in self.swaps:
            data = data.replace(old, new)
        # Hold back an end that might be the start of a name split across two reads.
        keep = 0
        for old, _new in self.swaps:
            for k in range(min(len(old) - 1, len(data)), 0, -1):
                if data.endswith(old[:k]):
                    keep = max(keep, k)
                    break
        self.carry = data[len(data) - keep:] if keep else b""
        return data[:len(data) - keep] if keep else data

    def resize(self, cols: int, rows: int) -> None:
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def write(self, text: str) -> None:
        os.write(self.fd, text.encode())

    def stop(self) -> None:
        # Closing the terminal hangs up on everything in it, the deck it started included.
        try:
            os.close(self.fd)
        except OSError:
            pass
        try:
            os.kill(self.pid, signal.SIGHUP)
        except OSError:
            pass


async def main() -> None:
    port, home = int(sys.argv[1]), Path(sys.argv[2])
    bindir = sys.argv[3] if len(sys.argv) > 3 else ""
    shell = Shell(home, bindir)

    async def page(_request: web.Request) -> web.Response:
        return web.Response(text=PAGE, content_type="text/html")

    async def pty_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if shell.backlog:
            await ws.send_bytes(bytes(shell.backlog))
        shell.clients.add(ws)
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                if "resize" in m:
                    shell.resize(*m["resize"])
                if "input" in m:
                    shell.write(m["input"])
        finally:
            shell.clients.discard(ws)
        return ws

    app = web.Application()
    app.router.add_get("/", page)
    app.router.add_get("/pty", pty_ws)
    app.router.add_get("/xterm.js", lambda _r: web.FileResponse(XTERM / "lib" / "xterm.js"))
    app.router.add_get("/xterm.css", lambda _r: web.FileResponse(XTERM / "css" / "xterm.css"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    print(f"Terminal at http://127.0.0.1:{port}/ (home {home}). Ctrl-C stops it.", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        shell.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
