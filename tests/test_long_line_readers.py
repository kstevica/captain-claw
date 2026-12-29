"""A program may print a line of any length: whoever reads it goes on.

asyncio's ``readline()`` raises ValueError on a line over the stream's limit
(64 KB by default). A mini-app that printed one hung on its next prints, a long
``claude -p`` reply ended in an error, litert-lm ran into its time limit, a long
request ended Captain's own MCP server, and one answer over 16 MB made another
MCP server unusable. The shell tool has its own test (test_shell_long_lines).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import deque
from types import SimpleNamespace

import pytest

from captain_claw import llm, mcp_serve
from captain_claw.flight_deck import app_runtime
from captain_claw.flight_deck.mcp_transport import MCPTransportError, StdioTransport
from captain_claw.line_reader import Line, read_line, read_line_within
from captain_claw.llm import ClaudeCLIProvider, LiteRTProvider, Message

unix_only = pytest.mark.skipif(os.name == "nt", reason="the programs are Unix scripts")

LONG = 300_000          # well over the 64 KB, and more than a pipe holds
PROMPT_S = 15           # nothing here takes long; a reader that stopped would hang


def _program(tmp_path, body: str) -> str:
    path = tmp_path / "program"
    path.write_text(f"#!{sys.executable}\nimport json, sys\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def _stream(data: bytes, limit: int = 8, step: int | None = None) -> asyncio.StreamReader:
    """A stream with *data* on it: at once, or *step* bytes at a time."""
    stream = asyncio.StreamReader(limit=limit)
    if step is None:
        stream.feed_data(data)
        stream.feed_eof()
        return stream

    async def _feed() -> None:
        for i in range(0, len(data), step):
            stream.feed_data(data[i:i + step])
            await asyncio.sleep(0)
        stream.feed_eof()

    stream._feeding = asyncio.create_task(_feed())      # kept, or it may be collected
    return stream


# ── the reader itself ────────────────────────────────────────────────


@pytest.mark.parametrize("step", [None, 1, 3, 8, 11])
@pytest.mark.parametrize("last", [b"end\n", b"end", b"e" * 50, b""])
async def test_lines_of_any_length_come_back_whole_and_in_order(step, last):
    lines = [b"a\n", b"\n", b"12345678\n", b"123456789\n", b"x" * 100 + b"\n", b"b\n", last]
    stream = _stream(b"".join(lines), step=step)
    got = []
    while line := await read_line(stream):
        got.append(line)
    assert got == [line for line in lines if line]
    assert await read_line(stream) == b""


@pytest.mark.parametrize("step", [None, 1, 3, 8, 11])
async def test_a_line_over_the_limit_keeps_its_start_and_end(step):
    stream = _stream(b"0123456789\n0123456789A\nnext\n" + b"s" * 40 + b"e" * 40, step=step)
    assert await read_line_within(stream, 10) == Line(b"0123456789\n")     # just fits
    assert await read_line_within(stream, 10) == Line(b"01234", 1, b"6789A\n")
    assert await read_line_within(stream, 10) == Line(b"next\n")
    assert await read_line_within(stream, 10) == Line(b"sssss", 70, b"eeeee")
    assert await read_line_within(stream, 10) == Line(b"")


def test_the_text_of_a_line_says_what_is_missing():
    assert Line("č\n".encode()).text() == "č"
    text = Line(b"start", 1_234, b"end\n").text()
    assert text.startswith("start ") and text.endswith(" end") and "1,234 bytes" in text


# ── a mini-app's output ──────────────────────────────────────────────


@unix_only
@pytest.mark.parametrize("name", ["stdout", "stderr"])
async def test_an_app_that_prints_a_long_line_goes_on(tmp_path, name):
    program = _program(tmp_path, (
        f"out = sys.{name}\n"
        "print('before', file=out)\n"
        f"print('[' + 'x' * {LONG} + ']', file=out)\n"
        # More than the pipe and the reader hold: it blocks unless it is read.
        "for i in range(20): print(i, 'y' * 50_000, file=out)\n"
        "print('after', file=out)\n"))
    process = await asyncio.create_subprocess_exec(
        program, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    ring: deque[str] = deque(maxlen=100)
    log = tmp_path / "app.log"
    try:
        await asyncio.wait_for(app_runtime.AppRuntime()._pump_stream(
            SimpleNamespace(slug="demo"), getattr(process, name), ring, log, name), PROMPT_S)
        assert await asyncio.wait_for(process.wait(), PROMPT_S) == 0
    finally:
        if process.returncode is None:
            process.kill()
    assert len(ring) == 23 and ring[0] == "before" and ring[-1] == "after"
    assert ring[2] == "0 " + "y" * 50_000                   # under the limit: untouched
    # Of the long line a part, in the ring and in the log.
    assert ring[1].startswith("[xxx") and ring[1].endswith("xxx]") and "left out here" in ring[1]
    assert len(ring[1]) < app_runtime._LOG_LINE_BYTES + 200
    assert log.read_text(encoding="utf-8").splitlines() == list(ring)


# ── claude -p and litert-lm ──────────────────────────────────────────


@unix_only
async def test_a_long_claude_reply_comes_through(tmp_path):
    provider = ClaudeCLIProvider(model="sonnet")
    provider.cli_path = _program(tmp_path, (
        "sys.stdin.read()\n"
        f"text = 'w' * {LONG}\n"
        "print(json.dumps({'type': 'assistant', 'message': "
        "{'model': 'm', 'content': [{'type': 'text', 'text': text}]}}))\n"
        "print(json.dumps({'type': 'result', 'is_error': False, 'result': text}))\n"))

    async def _reply() -> str:
        return "".join([c async for c in provider.complete_streaming(
            [Message(role="user", content="hi")])])

    assert await asyncio.wait_for(_reply(), PROMPT_S) == "w" * LONG


@unix_only
async def test_a_long_line_from_litert_lm_is_part_of_the_reply(tmp_path, monkeypatch):
    def _no_dump(*_args, **_kwargs):
        raise OSError("no prompt dump from a test")

    monkeypatch.setattr(llm, "open", _no_dump, raising=False)
    monkeypatch.setenv("LITERT_CLI_BIN", _program(tmp_path, (
        f"print('a' * {LONG}); print('b' * {LONG}); print('c' * {LONG}, file=sys.stderr); print('done')\n")))
    monkeypatch.setenv("LITERT_CLI_TIMEOUT_SECONDS", "5")
    provider = LiteRTProvider.__new__(LiteRTProvider)       # no model file needed
    provider.model_path, provider._backend, provider.request_timeout = "m.litertlm", "cpu", 0
    reply = await asyncio.wait_for(
        provider._complete_via_cli([Message(role="user", content="hi")]), PROMPT_S)
    assert reply == "a" * LONG + "\n" + "b" * LONG + "\ndone\n"


# ── Captain as an MCP server ─────────────────────────────────────────


async def test_a_long_mcp_request_is_read_and_the_next_one_too():
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"text": "p" * LONG}},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    stream = _stream("".join(json.dumps(r) + "\n" for r in requests).encode(), limit=2 ** 16)
    assert [await mcp_serve._read_message(stream) for _ in range(3)] == [*requests, None]


# ── an MCP server's output ───────────────────────────────────────────

# Answers each request with a text of the length asked for, laid out as asked:
# "first" and "last" are where servers write the id. What "print" holds goes
# out as a line of its own before the answer.
SERVER = """
for line in sys.stdin:
    msg = json.loads(line)
    ask = msg.get("params") or {}
    if "id" not in msg or ask.get("silent"):
        continue
    if ask.get("print"):
        print(ask["print"] * ask["times"], flush=True)
    if ask.get("stderr"):
        print("e" * ask["stderr"], file=sys.stderr, flush=True)
    result = {"text": "z" * ask.get("n", 0)}
    answer = {
        "first": {"jsonrpc": "2.0", "id": msg["id"], "result": result},
        "last": {"result": result, "jsonrpc": "2.0", "id": msg["id"]},
        "nearly last": {"result": result, "id": msg["id"], "jsonrpc": "2.0"},
        "unknown": {"result": result, "id": msg["id"], "x": 1},
    }[ask.get("id_at", "first")]
    print(json.dumps(answer), flush=True)
"""
LIMIT = 100_000


@pytest.fixture
async def server(tmp_path, monkeypatch):
    monkeypatch.setattr(StdioTransport, "_STDOUT_LINE_LIMIT", LIMIT)
    transport = StdioTransport({"command": _program(tmp_path, SERVER)})
    yield transport
    await asyncio.wait_for(transport.close(), PROMPT_S)


async def _ask(server, **params) -> int:
    answer = await asyncio.wait_for(server.request("ask", params), PROMPT_S)
    return len(answer["text"])


async def _silent_call(server) -> asyncio.Task:
    """A call the server never answers."""
    call = asyncio.create_task(server.request("ask", {"silent": True}))
    while not server._pending:
        await asyncio.sleep(0.01)
    return call


@unix_only
@pytest.mark.parametrize("n", [LIMIT + 1, 7 * LIMIT + 13])
@pytest.mark.parametrize("id_at", ["first", "last", "nearly last"])
async def test_an_answer_over_the_limit_fails_its_call_only(server, id_at, n):
    assert await _ask(server, n=LIMIT - 1_000) == LIMIT - 1_000
    pid = server._proc.pid
    other = await _silent_call(server)
    with pytest.raises(MCPTransportError, match="too large"):
        await _ask(server, n=n, id_at=id_at)
    # Back in step, with the same server; who else waits still does.
    assert [await _ask(server, n=i) for i in (3, LIMIT - 1_000, 0)] == [3, LIMIT - 1_000, 0]
    assert server._proc.pid == pid and not other.done()
    other.cancel()


@unix_only
async def test_an_oversized_answer_that_does_not_say_whose_it_is_fails_all(server):
    """Better than a call that waits for ever."""
    other = await _silent_call(server)
    with pytest.raises(MCPTransportError, match="too large"):
        await _ask(server, n=2 * LIMIT, id_at="unknown")
    with pytest.raises(MCPTransportError, match="too large"):
        await asyncio.wait_for(other, PROMPT_S)
    assert await _ask(server, n=5) == 5


@unix_only
@pytest.mark.parametrize("line", [
    "just a log line ",
    '{"jsonrpc": "2.0", "method": "notifications/message", "params": 1} ',
    '{"method": "notifications/message", "params": 1} ',
    '{"jsonrpc": "2.0", "id": 1, "method": "sampling/createMessage"} ',
], ids=["no JSON", "notification", "notification, method first", "the server's request"])
async def test_an_oversized_line_that_is_no_answer_fails_nothing(server, line):
    assert await _ask(server, print=line, times=3 * LIMIT // len(line), n=5) == 5


@unix_only
async def test_a_long_line_on_stderr_does_not_block_the_server(server):
    assert await _ask(server, stderr=20 * LIMIT, n=1) == 1
    assert await _ask(server, stderr=20 * LIMIT, n=2) == 2
