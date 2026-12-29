"""Stop, a time limit and a finished command: what becomes of the processes.

Three things went wrong together. Stop in the chat was only read between two
steps of a turn, so a command that was running went on. Ending a command ended
its shell alone: of ``build && test`` the program at work lived on and held the
output pipes, and the tool call waited for it without a limit. And a command
that printed a line every second was ended after ``timeout`` seconds, though
the tool's description says each line restarts that count.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from captain_claw import proc_tree
from captain_claw.agent import Agent
from captain_claw.config import get_config, set_config
from captain_claw.exceptions import ToolExecutionError
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.plan_mode import PlanExecutor
from captain_claw.session import Session
from captain_claw.task_graph import COMPLETED, OrchestratorTask, TaskGraph
from captain_claw.tools import registry as registry_mod
from captain_claw.tools import shell as shell_mod
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult, unless_aborted
from captain_claw.tools.shell import ShellTool

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the commands are written for a Unix shell")

PY = sys.executable
# Well under the time any of the commands below would take by itself (minutes),
# with room for a busy machine.
PROMPT_S = 8.0


def _alive(mark: str) -> list[int]:
    """The pids of the programs (not the shells around them) with *mark*."""
    out = subprocess.run(["ps", "-axo", "pid=,stat=,args="], capture_output=True, text=True).stdout
    rows = [line.split(None, 2) for line in out.splitlines()]
    return [int(r[0]) for r in rows
            if len(r) == 3 and mark in r[2] and "Z" not in r[1] and not r[2].startswith(("/bin/sh", "sh "))]


async def _gone(mark: str) -> bool:
    for _ in range(40):
        if not _alive(mark):
            return True
        await asyncio.sleep(0.05)
    return False


async def _started(mark: str) -> None:
    for _ in range(200):
        if _alive(mark):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the command never started")


@pytest.fixture()
def nap():
    """A ``sleep`` of minutes nobody else runs; whatever is left of it is
    ended after the test."""
    word = f"sleep 300.{random.randrange(10**6, 10**7)}"
    yield word
    for pid in _alive(word):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@pytest.fixture(params=["own session", "at a terminal"])
def session_mode(request, monkeypatch):
    """Both ways a command is started: in a session of its own (an agent run
    by Flight Deck), or sharing the terminal of an agent run by hand."""
    monkeypatch.setattr(proc_tree, "_has_terminal", lambda: request.param == "at a terminal")
    return request.param


@pytest.fixture()
def tools():
    old = get_config().model_copy(deep=True)
    cfg = old.model_copy(deep=True)
    cfg.tools.shell.default_policy = "allow"
    cfg.tools.shell.blocked, cfg.tools.shell.deny_patterns = [], []
    set_config(cfg)
    registry = ToolRegistry()
    registry.register(ShellTool())
    yield registry
    set_config(old)


SHAPES = {
    "single": "{nap}",
    "and": "true && {nap}; true",
    "then": "echo first; {nap}; echo last",
    "pipe": "{nap} | cat",
    "subshell": "(cd / && {nap}); true",
}


# ── Ending a command ends all of it ──────────────────────────────────


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_a_silent_command_is_ended_with_everything_it_started(tools, nap, session_mode, shape):
    started = time.monotonic()
    result = await tools.execute("shell", {"command": SHAPES[shape].format(nap=nap), "timeout": 1})
    assert time.monotonic() - started < PROMPT_S
    assert not result.success and "timed out after 1s of inactivity" in result.error
    assert await _gone(nap)


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_an_abort_ends_the_command_with_everything_it_started(tools, nap, session_mode, shape):
    abort = asyncio.Event()
    call = asyncio.create_task(tools.execute(
        "shell", {"command": SHAPES[shape].format(nap=nap)}, abort_event=abort))
    await _started(nap)
    abort.set()
    with pytest.raises(ToolExecutionError, match="Execution aborted$"):
        await asyncio.wait_for(call, PROMPT_S)
    assert await _gone(nap)


async def test_a_cancelled_call_ends_the_command_with_everything_it_started(tools, nap, session_mode):
    call = asyncio.create_task(tools.execute("shell", {"command": f"true && {nap}; true"}))
    await _started(nap)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, PROMPT_S)
    assert await _gone(nap)


@pytest.mark.parametrize("apart", ["process_group=0", "start_new_session=True"])
async def test_a_program_that_left_the_group_is_ended_too(tools, nap, session_mode, apart, tmp_path):
    """`timeout 600 build` runs in a group of its own, a supervisor's worker
    often in a session of its own."""
    script = tmp_path / "supervisor.py"
    script.write_text(f"import subprocess\nsubprocess.run({nap.split()!r}, {apart})\n")
    abort = asyncio.Event()
    call = asyncio.create_task(tools.execute(
        "shell", {"command": f"{PY} {script}; true"}, abort_event=abort))
    await _started(nap)
    abort.set()
    with pytest.raises(ToolExecutionError):
        await asyncio.wait_for(call, PROMPT_S)
    assert await _gone(nap)


async def test_pipes_held_from_outside_do_not_hold_the_answer(tools, nap, monkeypatch):
    """Whatever survives (here: nothing is ended at all), the wait has an end."""
    monkeypatch.setattr(shell_mod, "kill_tree", lambda pid: None)
    monkeypatch.setattr(shell_mod, "_END_WAIT", 0.3)
    started = time.monotonic()
    result = await tools.execute("shell", {"command": f"true && {nap}; true", "timeout": 1})
    assert not result.success and time.monotonic() - started < PROMPT_S


async def test_a_command_whose_output_cannot_be_read_is_not_left_running(tools, nap, monkeypatch):
    async def _broken(self, n=-1):
        raise OSError("the pipe is broken")

    monkeypatch.setattr(asyncio.StreamReader, "read", _broken)
    result = await tools.execute("shell", {"command": f"echo first; {nap}"})
    assert not result.success and "the pipe is broken" in result.error
    assert await _gone(nap)


def test_the_tree_of_no_command_is_nobodys():
    proc_tree.kill_tree(None)
    proc_tree.kill_tree(0)
    proc_tree.kill_tree(1)
    proc_tree.kill_tree(os.getpid())   # still here
    other = subprocess.Popen(["true"])
    other.wait()
    proc_tree.kill_tree(other.pid)     # ended and collected: its number is no longer ours


def test_a_process_name_with_brackets_is_read_right(tmp_path):
    parents = proc_tree._parents()
    assert parents[os.getpid()] == os.getppid()
    assert proc_tree._descendants(1, {2: 1, 3: 2, 4: 3, 9: 8}) == [2, 3, 4]


def test_windows_ends_the_tree_by_taskkill(monkeypatch):
    seen: list = []
    monkeypatch.setattr(proc_tree, "IS_WINDOWS", True)
    monkeypatch.setattr(proc_tree.subprocess, "run", lambda cmd, **kw: seen.append(cmd))
    monkeypatch.setattr(proc_tree.os, "kill", lambda pid, sig: seen.append((pid, sig)))
    assert proc_tree.own_session() == {}
    proc_tree.kill_tree(4242)
    assert seen == [["taskkill", "/PID", "4242", "/T", "/F"], (4242, signal.SIGTERM)]


# ── What a finished command left running stays ───────────────────────


async def test_a_server_with_its_output_in_a_file_answers_at_once_and_stays(tools, nap, session_mode):
    started = time.monotonic()
    result = await tools.execute("shell", {"command": f"{nap} > /dev/null 2>&1 &\necho started"})
    assert result.success and result.content == "started"
    assert time.monotonic() - started < PROMPT_S
    await asyncio.sleep(0.3)
    assert _alive(nap)


async def test_a_server_holding_the_output_stays_and_keeps_printing(tools, nap, session_mode, tmp_path):
    """`server &` without a file: its shell has ended, so the call ends well
    once the time is up — also when the server prints all the while — and the
    server can go on printing with nobody reading."""
    beat = tmp_path / "beat"
    server = tmp_path / "server.py"
    server.write_text(
        "import pathlib, sys, time\n"
        "for i in range(6000):\n"
        "    print('request', i, 'x' * 2000, flush=True)\n"
        f"    pathlib.Path({str(beat)!r}).write_text(str(i))\n"
        "    time.sleep(0.02)\n")
    result = await tools.execute(
        "shell", {"command": f"{PY} {server} '{nap}' & echo started", "timeout": 1})
    assert result.success and result.content.startswith("started")
    assert "left running" in result.content
    before = int(beat.read_text())
    await asyncio.sleep(1.5)
    assert _alive(nap) and int(beat.read_text()) > before + 10


async def test_stop_while_only_the_background_holds_the_call_ends_that_too(tools, nap, monkeypatch):
    monkeypatch.setattr(proc_tree, "_has_terminal", lambda: False)
    abort = asyncio.Event()
    call = asyncio.create_task(tools.execute("shell", {"command": f"{nap} &"}, abort_event=abort))
    await _started(nap)
    await asyncio.sleep(0.2)
    abort.set()
    with pytest.raises(ToolExecutionError):
        await asyncio.wait_for(call, PROMPT_S)
    assert await _gone(nap)


# ── Each printed line restarts the count ─────────────────────────────


async def test_a_command_that_prints_outlives_its_timeout(tools):
    started = time.monotonic()
    result = await tools.execute(
        "shell", {"command": "for i in 1 2 3 4 5; do echo line $i; sleep 0.6; done", "timeout": 1})
    assert result.success, result.error
    assert result.content.splitlines()[-1] == "line 5"
    assert time.monotonic() - started > 2.5


async def test_a_command_that_falls_silent_is_ended_and_says_what_it_printed(tools, nap):
    result = await tools.execute(
        "shell", {"command": f"echo done 1/9; sleep 0.6; echo done 2/9; {nap}", "timeout": 1})
    assert not result.success
    assert "after 1s of inactivity" in result.error and result.error.endswith("done 1/9\ndone 2/9")


async def test_printing_does_not_outlast_the_wall_limit(tools, monkeypatch):
    monkeypatch.setattr(shell_mod, "_HARD_WALL_TIME", 2)
    started = time.monotonic()
    result = await tools.execute(
        "shell", {"command": "while true; do echo tick; sleep 0.2; done", "timeout": 1})
    assert not result.success and "-minute limit" in result.error and "tick" in result.error
    assert time.monotonic() - started < PROMPT_S


async def test_a_scripts_own_timeout_is_taken_as_it_is(tools, nap):
    """A script gets at least two minutes by default, not when the call says
    how long it may be silent."""
    started = time.monotonic()
    result = await tools.execute(
        "shell", {"command": f"{PY} -c 'import time; time.sleep(300)' '{nap}'", "timeout": 1})
    assert not result.success and "after 1s" in result.error
    assert time.monotonic() - started < PROMPT_S


def test_the_tool_runner_leaves_the_ending_to_the_shell():
    assert ShellTool.timeout_is_argument
    assert ShellTool().timeout_seconds > shell_mod._HARD_WALL_TIME


# ── The tool runner ──────────────────────────────────────────────────


class _Slow(Tool):
    name = "slow"
    description = "Slow"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, stubborn: bool = False):
        self.stubborn, self.runs, self.over = stubborn, 0, asyncio.Event()

    async def execute(self, **kwargs):
        self.runs += 1
        while not self.over.is_set():
            try:
                await self.over.wait()
            except asyncio.CancelledError:
                if not self.stubborn:
                    raise
        return ToolResult(success=True, content="done")


async def test_a_call_stopped_before_it_began_does_nothing():
    registry, tool, abort = ToolRegistry(), _Slow(), asyncio.Event()
    registry.register(tool)
    abort.set()
    with pytest.raises(ToolExecutionError, match="Stopped before it ran. Execution aborted$"):
        await registry.execute("slow", {}, abort_event=abort)
    assert tool.runs == 0


async def test_a_tool_that_will_not_end_does_not_hold_the_person(monkeypatch):
    monkeypatch.setattr(registry_mod, "CANCEL_WAIT_S", 0.2)
    registry, tool, abort = ToolRegistry(), _Slow(stubborn=True), asyncio.Event()
    registry.register(tool)
    call = asyncio.create_task(registry.execute("slow", {}, abort_event=abort))
    await asyncio.sleep(0.05)
    abort.set()
    with pytest.raises(ToolExecutionError, match="aborted"):
        await asyncio.wait_for(call, 3)
    assert registry_mod._LEFT_BEHIND
    tool.over.set()
    await asyncio.sleep(0.05)
    assert not registry_mod._LEFT_BEHIND


async def test_a_wait_for_approval_ends_with_the_stop():
    closed: list[str] = []

    async def approval():
        try:
            await asyncio.sleep(300)
        finally:
            closed.append("card")

    async def answer():
        return "allowed"

    abort = asyncio.Event()
    assert await unless_aborted("mail", answer(), abort) == "allowed"
    assert await unless_aborted("mail", answer(), None) == "allowed"
    asyncio.get_running_loop().call_later(0.05, abort.set)
    with pytest.raises(ToolExecutionError, match="Execution aborted$"):
        await asyncio.wait_for(unless_aborted("mail", approval(), abort), 3)
    assert closed == ["card"]


# ── Stop in a turn ───────────────────────────────────────────────────


class _Note(Tool):
    name = "note"
    description = "Note"
    parameters = {"type": "object", "properties": {}, "required": []}
    runs = 0

    async def execute(self, **kwargs):
        type(self).runs += 1
        return ToolResult(success=True, content="noted")


class _Model(LLMProvider):
    provider = "openai"
    model = "stub"

    def __init__(self, *replies: LLMResponse):
        self.replies, self.calls = list(replies), 0

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None, **kw):
        self.calls += 1
        return self.replies.pop(0) if self.replies else LLMResponse(content="All done.")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text):
        return len(text.split()) or 1


def _agent(tools: ToolRegistry, model: _Model, saved: list) -> Agent:
    agent = Agent(provider=model)
    agent.session = Session(id="s1", name="default")
    agent._build_env_now_text = lambda: ""
    agent._initialized = True
    agent.tools = tools

    async def save_session(session):
        saved.append(len(session.messages))

    agent.session_manager = SimpleNamespace(save_session=save_session)
    return agent


@pytest.mark.parametrize("how", ["tool calls", "a command in the reply"])
async def test_stop_ends_the_running_command_and_the_turn(tools, nap, how):
    command = f"echo first; {nap}; echo last"
    if how == "tool calls":
        reply = LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="shell", arguments={"command": command}),
            ToolCall(id="c2", name="note", arguments={}),
        ])
    else:
        reply = LLMResponse(content=f"I'll run it:\n```bash\n{command}\n```")
    _Note.runs = 0
    tools.register(_Note())
    model, saved = _Model(reply), []
    agent = _agent(tools, model, saved)
    turn = asyncio.create_task(agent.complete("run the long check"))
    await _started(nap)
    agent.cancel_event.set()                       # what the chat's Stop does
    assert await asyncio.wait_for(turn, PROMPT_S) == "Request cancelled by user."

    assert await _gone(nap)
    assert agent._last_complete_cancelled and agent._last_complete_success is False
    assert not agent.cancel_event.is_set()
    assert model.calls == 1 and saved
    results = [m for m in agent.session.messages if m.get("role") == "tool"]
    assert "Execution aborted" in results[0]["content"]
    if how == "tool calls":
        # The second call never ran, and still has its answer in the history.
        assert _Note.runs == 0
        assert [m["tool_call_id"] for m in results] == ["c1", "c2"]
        assert results[1]["content"].startswith("Not run")

    # The stop is over with that turn.
    assert await agent.complete("and now?") == "All done."
    assert not agent._last_complete_cancelled


async def test_stop_before_a_reply_with_tool_calls_starts_none_of_them(tools):
    """Pressed while the model writes: what the reply asks for isn't done."""
    _Note.runs = 0
    tools.register(_Note())
    model = _Model(LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="note", arguments={})]))
    agent = _agent(tools, model, [])
    answer = model.complete

    async def pressed(*a, **kw):
        agent.cancel_event.set()
        return await answer(*a, **kw)

    model.complete = pressed
    assert await agent.complete("note it down") == "Request cancelled by user."
    assert _Note.runs == 0


async def test_the_chats_cancel_frame_reaches_the_running_command(tools, nap):
    from captain_claw.web.ws_handler import handle_ws_message

    agent = _agent(tools, _Model(LLMResponse(content="", tool_calls=[
        ToolCall(id="c1", name="shell", arguments={"command": f"true && {nap}; true"})])), [])

    async def resolve_agent(ws):
        return agent

    turn = asyncio.create_task(agent.complete("run the long check"))
    await _started(nap)
    await handle_ws_message(SimpleNamespace(resolve_agent=resolve_agent, agent=agent),
                            SimpleNamespace(), {"type": "cancel"})
    assert await asyncio.wait_for(turn, PROMPT_S) == "Request cancelled by user."
    assert await _gone(nap)


# ── Stop in a plan ───────────────────────────────────────────────────


def _plan(execute) -> tuple[SimpleNamespace, TaskGraph]:
    graph = TaskGraph(max_parallel=2)
    for tid in ("a", "b"):
        graph.add_task(OrchestratorTask(id=tid, title=tid, description="x", acceptance_criteria="ok"))
    return SimpleNamespace(_graph=graph, execute=execute), graph


async def test_stop_ends_the_plans_running_steps():
    ended: list[str] = []
    begun = asyncio.Event()

    async def execute(skip_synthesize: bool = False):
        graph.tasks["a"].status = COMPLETED
        begun.set()
        try:
            await asyncio.sleep(300)
        finally:
            ended.append("steps")

    orchestrator, graph = _plan(execute)
    stop, events = asyncio.Event(), []
    run = asyncio.create_task(PlanExecutor(orchestrator, broadcast=events.append, cancel_event=stop).run())
    await begun.wait()
    stop.set()
    stop.clear()   # a turn that sees the stop clears it
    result = await asyncio.wait_for(run, 3)
    assert ended == ["steps"]
    assert not result.ok and "cancelled by user" in result.error
    assert result.completed_steps == ["a"]
    assert any(e.get("cancelled") for e in events)


async def test_a_plan_that_is_cancelled_itself_stays_cancelled():
    begun, ended = asyncio.Event(), []

    async def execute(skip_synthesize: bool = False):
        begun.set()
        try:
            await asyncio.sleep(300)
        finally:
            ended.append("steps")

    orchestrator, _ = _plan(execute)
    run = asyncio.create_task(PlanExecutor(orchestrator, cancel_event=asyncio.Event()).run())
    await begun.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, 3)
    assert ended == ["steps"]
