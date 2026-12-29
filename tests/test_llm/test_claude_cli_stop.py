"""A stopped ``claude -p`` reply ends at once, and its CLI with it.

The CLI was killed and then waited for. asyncio's ``process.wait()`` returns
only once the program's pipes have ended, and a pipe with much unread output
is one asyncio has stopped reading: stopping such a reply never returned. And
a reply stopped before it was streamed (the prompt still going in, or a reply
fetched whole) left the CLI running, on the subscription.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import signal
import sys
import tempfile
import time

import pytest

from captain_claw import llm
from captain_claw.exceptions import LLMAPIError
from captain_claw.llm import ClaudeCLIProvider, Message

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in CLI is a Unix script")

PROMPT_S = 2.0

_CLI = '''
import json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
def started(*pids):
    (here / "part").write_text(" ".join(map(str, pids)))
    (here / "part").rename(here / "pids")
started(os.getpid())
def say(event):
    print(json.dumps(event), flush=True)
def word(text):
    say({"type": "stream_event", "event": {"type": "content_block_delta",
         "delta": {"type": "text_delta", "text": text}}})
'''


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class _Cli:
    """A stand-in for the ``claude`` program, and what became of it."""

    def __init__(self, folder):
        self.folder = folder

    def provider(self, code: str) -> ClaudeCLIProvider:
        (self.folder / "cli.py").write_text(_CLI + code)
        run = self.folder / "claude"
        run.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{self.folder / "cli.py"}"\n')
        run.chmod(0o755)
        return ClaudeCLIProvider(model="sonnet", cli_path=str(run))

    def pids(self) -> list[int]:
        with contextlib.suppress(OSError):
            return [int(p) for p in (self.folder / "pids").read_text().split()]
        return []

    async def started(self) -> None:
        for _ in range(200):
            if self.pids():
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the CLI never started")

    async def gone(self) -> bool:
        for _ in range(40):
            if not _alive(self.pids()[0]):
                return True
            await asyncio.sleep(0.05)
        return False


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    # A test in time was not saved by the limit on the wait.
    monkeypatch.setattr(llm, "_CLI_END_WAIT_S", PROMPT_S + 1)
    cli = _Cli(tmp_path)
    yield cli
    for pid in cli.pids():
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _ask(text: str = "hi", system: str = "") -> list[Message]:
    head = [Message(role="system", content=system)] if system else []
    return [*head, Message(role="user", content=text)]


FLOOD = "sys.stdin.read()\nfor i in range(20000): word(f'word {i} ')\ntime.sleep(60)\n"
ONE_WORD = "sys.stdin.read()\nword('first ')\ntime.sleep(60)\n"


@pytest.mark.parametrize("code", [FLOOD, ONE_WORD], ids=["much unread", "nothing unread"])
async def test_closing_a_reply_ends_it_at_once(cli, code):
    reply = cli.provider(code).complete_streaming(_ask())
    assert (await reply.__anext__()).split()[0] in ("word", "first")
    await asyncio.sleep(0.5)        # what nobody reads piles up
    await asyncio.wait_for(reply.aclose(), PROMPT_S)
    assert await cli.gone()


async def test_a_cancelled_reader_leaves_nothing_waiting(cli):
    """A reader that is cancelled between two pieces doesn't close the reply;
    Python does, in a task of its own, and that one hung unseen."""
    provider = cli.provider(FLOOD)

    async def _read():
        async for _ in provider.complete_streaming(_ask()):
            await asyncio.sleep(0.05)

    before = asyncio.all_tasks()
    reader = asyncio.create_task(_read())
    await cli.started()
    await asyncio.sleep(0.5)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    gc.collect()
    until = time.monotonic() + PROMPT_S
    while (left := asyncio.all_tasks() - before) and time.monotonic() < until:
        await asyncio.sleep(0.05)
    assert not left
    assert await cli.gone()


async def test_stopping_while_the_prompt_goes_in_ends_the_cli(cli, monkeypatch):
    spilled = cli.folder / "tmp"
    spilled.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spilled))
    reply = cli.provider("time.sleep(60)\n").complete_streaming(       # never reads its prompt
        _ask("x" * 2_000_000, system="s" * 200_001))
    first = asyncio.ensure_future(reply.__anext__())
    await cli.started()
    assert list(spilled.iterdir())      # the long system prompt went to a file
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, PROMPT_S)
    assert await cli.gone()
    assert not list(spilled.iterdir())


async def test_stopping_a_reply_fetched_whole_ends_the_cli(cli):
    call = asyncio.create_task(cli.provider("time.sleep(60)\n").complete(_ask()))
    await cli.started()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, PROMPT_S)
    assert await cli.gone()


async def test_a_reply_that_takes_too_long_ends_the_cli_and_says_so(cli):
    provider = cli.provider("time.sleep(60)\n")
    provider.timeout = 1
    provider.request_timeout = None
    with pytest.raises(LLMAPIError, match="timed out after 1s"):
        await asyncio.wait_for(provider.complete(_ask()), 1 + PROMPT_S)
    assert await cli.gone()


async def test_a_whole_reply_still_arrives(cli):
    done = json.dumps({"type": "result", "is_error": False, "result": "Hello!"})
    reply = cli.provider(f"sys.stdin.read()\nword('Hel')\nword('lo!')\nprint('''{done}''')\n")
    assert "".join([piece async for piece in reply.complete_streaming(_ask())]) == "Hello!"
    assert await cli.gone()


async def test_a_program_the_cli_left_behind_does_not_hold_the_answer(cli, monkeypatch):
    """It has the CLI's output open for as long as it runs."""
    monkeypatch.setattr(llm, "_CLI_END_WAIT_S", 0.3)
    done = json.dumps({"type": "result", "is_error": False, "result": "Hello!"})
    reply = cli.provider(
        "sys.stdin.read()\nhelper = subprocess.Popen(['sleep', '60'])\n"
        f"started(os.getpid(), helper.pid)\nword('Hello!')\nprint('''{done}''')\n")

    async def _whole():
        return [piece async for piece in reply.complete_streaming(_ask())]

    assert await asyncio.wait_for(_whole(), llm._CLI_END_WAIT_S + PROMPT_S) == ["Hello!"]
    assert await cli.gone()
    assert _alive(cli.pids()[1])        # not ours to end
