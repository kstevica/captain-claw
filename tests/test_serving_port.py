"""A served user's process binds the port its deck gave it, and no other.

Found by P0 (docs/serving-closed-agents-plan.md §4): a stopped process's port
stays in TIME_WAIT for up to a minute, and the agent's strict port probe (no
SO_REUSEADDR) took it as busy and moved to the next port, which the user's
sandbox refuses to bind; the process exited. So a restart within a minute of a
stop (a crash, a new release) failed. While serving, the process now binds its
own port with SO_REUSEADDR, waits a few seconds for a process still holding
it, and never takes another. Other agents still take the next free port.
"""

from __future__ import annotations

import asyncio
import socket

import pytest
from aiohttp import web

from captain_claw import serving
from captain_claw import web_server as ws


def _listener(port: int = 0, *, reuse: bool = False) -> socket.socket:
    s = socket.socket()
    if reuse:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen()
    return s


def _left_in_time_wait() -> int:
    """A port whose listener is gone, with the server's side of a closed
    connection in TIME_WAIT on it (the server closed first, as a stopped
    process does). Its listener had SO_REUSEADDR, as aiohttp's has on Unix:
    on Linux a TIME_WAIT can be bound over only when both sockets say so."""
    listener = _listener(reuse=True)
    port = listener.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port), timeout=5)
    conn, _ = listener.accept()
    conn.close()                    # the server closes first...
    assert client.recv(1) == b""    # ...the client sees it and closes too
    client.close()
    listener.close()
    return port


async def _runner() -> web.AppRunner:
    runner = web.AppRunner(web.Application())
    await runner.setup()
    return runner


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture
def serving_on(monkeypatch, tmp_path):
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(tmp_path / "template"))
    monkeypatch.setattr(ws, "SERVING_BIND_WAIT_S", 0.05)


async def test_a_served_process_binds_its_port_left_in_time_wait(serving_on):
    port = _left_in_time_wait()
    assert not ws._probe_port_free("127.0.0.1", port)   # what moved it to another port before
    runner = await _runner()
    try:
        assert await ws._bind_port(runner, "127.0.0.1", port) == port
        assert _listening(port)
    finally:
        await runner.cleanup()


async def test_a_served_process_never_takes_another_port(serving_on, monkeypatch):
    monkeypatch.setattr(ws, "SERVING_BIND_TRIES", 3)
    held = _listener()
    port = held.getsockname()[1]
    runner = await _runner()
    try:
        with pytest.raises(RuntimeError, match=str(port)):
            await ws._bind_port(runner, "127.0.0.1", port)
        assert not any(getattr(site, "_server", None) for site in runner.sites)   # nothing bound elsewhere
    finally:
        await runner.cleanup()
        held.close()


async def test_a_served_process_waits_for_the_process_before_it(serving_on):
    held = _listener()
    port = held.getsockname()[1]
    runner = await _runner()

    async def let_go():
        await asyncio.sleep(0.2)
        held.close()

    going = asyncio.create_task(let_go())
    try:
        assert await ws._bind_port(runner, "127.0.0.1", port) == port
    finally:
        await going
        await runner.cleanup()


async def test_other_agents_still_take_the_next_free_port(monkeypatch):
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    held = _listener()
    port = held.getsockname()[1]
    runner = await _runner()
    try:
        got = await ws._bind_port(runner, "127.0.0.1", port)
        assert got > port and _listening(got)
    finally:
        await runner.cleanup()
        held.close()
