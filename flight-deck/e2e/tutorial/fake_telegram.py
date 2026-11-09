"""A stand-in for Telegram's Bot API, for the demo deck's team bot.

    python fake_telegram.py <port>

run.sh points the deck at it (FD_TELEGRAM_API_BASE): the team bot's token is a
placeholder, and against the real Telegram the Connections card said "Telegram
rejected the bot token" on camera. Here the bot is @NorthwindTeamBot, with
Secretary Mode on and group privacy off, and nobody ever writes to it:
getUpdates waits out its long poll and comes back empty. Every other method
says ok. Nothing leaves this machine.
"""

from __future__ import annotations

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ME = {
    "id": 7000000001, "is_bot": True, "first_name": "Northwind", "username": "NorthwindTeamBot",
    "can_join_groups": True, "can_read_all_group_messages": True, "can_connect_to_business": True,
}
LONGEST_POLL = 20  # seconds; the deck asks for longer and simply polls again


class Bot(BaseHTTPRequestHandler):
    def _answer(self) -> None:
        url = urlparse(self.path)
        m = re.match(r"^/bot[^/]+/(\w+)$", url.path)
        if not m:
            self._send(404, {"ok": False, "error_code": 404, "description": "Not Found"})
            return
        method = m.group(1)
        params = {k: v[-1] for k, v in parse_qs(url.query).items()}
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            try:
                params.update(json.loads(self.rfile.read(length) or b"{}"))
            except ValueError:
                pass
        if method == "getMe":
            self._send(200, {"ok": True, "result": ME})
        elif method == "getUpdates":
            time.sleep(min(float(params.get("timeout") or 0), LONGEST_POLL))
            self._send(200, {"ok": True, "result": []})
        else:
            self._send(200, {"ok": True, "result": True})

    do_GET = _answer
    do_POST = _answer

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args) -> None:  # quiet: one line per call is noise
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Bot).serve_forever()
