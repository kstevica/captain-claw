"""A scripted OpenAI-compatible model for the tutorial videos.

Real Captain agents run on it (provider ``openai``, ``base_url`` pointing here),
so everything the deck shows is the real thing: the Activity panel, the files
and tables an agent makes, the tool-call register. Only the model's words are
scripted, which makes every take the same.

How it answers:

- The newest message from the person picks a rule from ``replies/*.json``
  (first ``match`` regex that hits, case-insensitive).
- A rule's ``steps`` run in order, one per model call: a step with ``tool``
  answers with that tool call (skipped when the agent didn't offer the tool);
  a step with ``text`` answers with that text, streamed at reading speed. The
  step is chosen by how many tool results came back since the person's message.
- Background calls the agent makes on its own (no tools offered: titles,
  summaries, suggestions) get a short neutral answer, or a ``side`` rule's.
- Nothing matched: a polite one-line answer, so a stray message never hangs.

    python fake_model.py PORT [LOG.jsonl]

Every request is appended to LOG (default: requests.jsonl next to this file):
the first thing to read when a scene's agent does something unexpected.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 26990
LOG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, ".run", "model-requests.jsonl")
MODEL = "demo-model"
# Reading speed for streamed text: characters per chunk and the pause between chunks.
CHUNK = int(os.environ.get("FAKE_CHUNK", "18"))
PAUSE = float(os.environ.get("FAKE_PAUSE", "0.035"))

_lock = threading.Lock()
# How many calls each failing rule has failed so far ("fail_times").
_failed: dict[str, int] = {}


def load_rules() -> tuple[list[dict], list[dict]]:
    """Turn rules and side rules from every replies/*.json, in file-name order."""
    turns, sides = [], []
    for path in sorted(glob.glob(os.path.join(HERE, "replies", "*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for rule in data.get("turns", []):
            rule["_re"] = re.compile(rule["match"], re.I | re.S)
            rule["_file"] = os.path.basename(path)
            turns.append(rule)
        for rule in data.get("side", []):
            rule["_re"] = re.compile(rule["match"], re.I | re.S)
            sides.append(rule)
    return turns, sides


def text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def person_said(messages: list[dict]) -> tuple[str, int]:
    """The person's newest message (with any context the agent wrapped round it) and its index."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user":
            return text_of(m.get("content")), i
    return "", -1


def tool_results_since(messages: list[dict], index: int) -> int:
    return sum(1 for m in messages[index + 1:] if m.get("role") == "tool")


def offered(body: dict) -> set[str]:
    names = set()
    for t in body.get("tools") or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if fn and fn.get("name"):
            names.add(fn["name"])
    return names


def decide(body: dict) -> dict:
    """{"text": str} or {"tool": name, "args": dict}."""
    turns, sides = load_rules()  # re-read each call: edit replies while the deck runs
    messages = body.get("messages") or []
    said, at = person_said(messages)
    tools = offered(body)
    if not tools:
        everything = "\n".join(text_of(m.get("content")) for m in messages)
        for rule in sides:
            if rule["_re"].search(everything):
                return {"text": rule["text"]}
        return {"text": "Noted."}
    for rule in turns:
        if not rule["_re"].search(said):
            continue
        # A rule can fail its first calls ("fail": HTTP status, "fail_times": how
        # many), for a scene that shows an error and Try again. The agent retries
        # a failed call by itself, so it takes several in a row to fail a turn.
        key = rule["_file"] + ":" + rule["match"]
        if rule.get("fail") and _failed.get(key, 0) < int(rule.get("fail_times", 1)):
            _failed[key] = _failed.get(key, 0) + 1
            return {"fail": int(rule["fail"]), "_rule": key[:60]}
        done = tool_results_since(messages, at)
        steps = [s for s in rule["steps"] if "text" in s or s.get("tool") in tools]
        if done < len(steps):
            return dict(steps[done], _rule=rule["_file"] + ":" + rule["match"][:40])
        return {"text": "Done."}
    # A prompt no rule knows (a skill card Captain wrote, a stray message): a short,
    # neutral answer, so it never hangs and never pretends to have done work.
    # It ends on a question: an answer that only promises work ("I'll…") reads
    # as a stall to the agent, which then nudges the model again.
    return {"text": "Happy to help with that. Is there anything specific you'd like me to focus on?"}


def completion(answer: dict) -> dict:
    msg: dict = {"role": "assistant", "content": None}
    if "tool" in answer:
        msg["tool_calls"] = [{"id": f"call_{int(time.time() * 1000)}", "type": "function",
                              "function": {"name": answer["tool"], "arguments": json.dumps(answer.get("args", {}))}}]
        finish = "tool_calls"
    else:
        msg["content"] = answer["text"]
        finish = "stop"
    return {"id": "fake", "object": "chat.completion", "created": int(time.time()), "model": MODEL,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1800, "completion_tokens": 120, "total_tokens": 1920}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def _chunk(self, delta: dict, finish: str | None = None) -> None:
        d = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL,
             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        answer = decide(body)
        said, _ = person_said(body.get("messages") or [])
        with _lock:
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "stream": bool(body.get("stream")),
                                    "tools": sorted(offered(body)), "said": said[-200:],
                                    "answer": {k: v for k, v in answer.items() if k != "text"} | (
                                        {"text": answer["text"][:80]} if "text" in answer else {})}) + "\n")
        time.sleep(float(answer.get("think", 0.6)))
        if "fail" in answer:
            self._json(answer["fail"], {"error": {"message": "The model couldn't handle this request right now.",
                                                  "type": "invalid_request_error", "code": answer["fail"]}})
            return
        if not body.get("stream"):
            self._json(200, completion(answer))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if "tool" in answer:
            self._chunk({"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": f"call_{int(time.time() * 1000)}", "type": "function",
                "function": {"name": answer["tool"], "arguments": json.dumps(answer.get("args", {}))}}]})
            self._chunk({}, "tool_calls")
        else:
            text = answer["text"]
            self._chunk({"role": "assistant", "content": ""})
            for i in range(0, len(text), CHUNK):
                self._chunk({"content": text[i:i + CHUNK]})
                time.sleep(PAUSE)
            self._chunk({}, "stop")
        usage = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL,
                 "choices": [], "usage": {"prompt_tokens": 1800, "completion_tokens": 120, "total_tokens": 1920}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
