"""Two small MCP servers for the admin video's Chapter 14, made up for Northwind.

    python demo_mcp.py http <port>     # the tender portal, over Streamable HTTP (POST /mcp)
    python demo_mcp.py stdio           # the company handbook, over stdin/stdout

run.sh starts the HTTP one at http://tenders.northwind.localhost:26993/mcp, and
puts bin/ on the deck's PATH, so the stdio one is the command
`northwind-handbook-mcp`. Plain JSON-RPC (initialize, tools/list, tools/call),
answered from the lists below: no SDK, nothing outside this machine.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = "2025-03-26"

TENDERS = {
    "name": "northwind-tenders",
    "tools": [
        {"name": "search_tenders", "description": "Search open public tenders by keyword and region.",
         "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "region": {"type": "string"}},
                         "required": ["query"]}},
        {"name": "get_tender", "description": "One tender: buyer, deadline, lots and documents.",
         "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
        {"name": "list_deadlines", "description": "Deadlines of the tenders Northwind is bidding on.",
         "inputSchema": {"type": "object", "properties": {}}},
    ],
    "answer": "Fleet study, Region Midtjylland: deadline 4 December 2026, 12:00.",
}
HANDBOOK = {
    "name": "northwind-handbook",
    "tools": [
        {"name": "search_handbook", "description": "Search Northwind's company handbook.",
         "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        {"name": "get_policy", "description": "One policy from the handbook, in full.",
         "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    ],
    "answer": "Travel: book economy for trips under six hours; the client is billed at cost.",
}


def handle(server: dict, msg: dict) -> dict | None:
    """The JSON-RPC answer to *msg*, or None for a notification."""
    if "id" not in msg:
        return None
    method, rid = msg.get("method"), msg["id"]
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                  "serverInfo": {"name": server["name"], "version": "1.0.0"}}
    elif method == "tools/list":
        result = {"tools": server["tools"]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": server["answer"]}], "isError": False}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"No method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


class Http(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            msg = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            msg = {}
        reply = handle(TENDERS, msg) if isinstance(msg, dict) else None
        if reply is None:
            self.send_response(202)
            self.end_headers()
            return
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Mcp-Session-Id", "northwind-demo")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args) -> None:
        pass


def stdio() -> None:
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        reply = handle(HANDBOOK, msg) if isinstance(msg, dict) else None
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:2] == ["http"]:
        ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Http).serve_forever()
    else:
        stdio()
