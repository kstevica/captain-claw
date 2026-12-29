"""A long step on the machine reports on itself and can be asked about.

An agent ran a program for five minutes on four full cores. The chat said "no
output yet", and "what's happening?" waited for the command to end. Now the
running call is measured (``proc_stats``), reports by itself on the narration
line, and a question about it is answered beside the run by the run's own
model — from the run's last request, so nothing of the run changes.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types

import pytest

from captain_claw import proc_stats, run_watch
from captain_claw.llm import LLMResponse, Message
from captain_claw.tools.registry import ToolRegistry
from captain_claw.tools.shell import ShellTool

PY = sys.executable
BUSY = f'"{PY}" -c "while True: pass"'


class _Provider:
    supports_tools = True

    def __init__(self, text="", error=None, wait=0.0):
        self.text, self.error, self.wait, self.calls = text, error, wait, []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls.append({"messages": messages, "tools": tools, "max_tokens": max_tokens})
        if self.wait:
            await asyncio.sleep(self.wait)
        if self.error:
            raise self.error
        return LLMResponse(content=self.text, tool_calls=[], model="m", usage={})


class _Agent:
    """The parts of an agent the watcher touches."""

    def __init__(self, provider=None, watched=True):
        self.provider = provider or _Provider()
        self.said: list[tuple[str, str]] = []
        self.frames: list[dict] = []
        self.usage: list[str] = []
        self.ws_broadcast = self.frames.append
        self._turn_request_messages = [Message(role="system", content="S"), Message(role="user", content="run it")]
        self._turn_request_tools = [{"name": "shell"}]
        run_watch.begin_turn(self, watched=watched)

    def narration_callback(self, text, iteration=0, source=""):
        self.said.append((source, text))

    async def _gate_outgoing(self, messages, label=""):
        return messages

    async def _enforce_guard(self, **_):
        return True, ""

    def _record_usage_to_db(self, **kw):
        self.usage.append(kw["interaction_label"])


@pytest.fixture()
def quick(monkeypatch):
    monkeypatch.setattr(run_watch, "ANNOUNCE_AFTER_S", 0.05)
    monkeypatch.setattr(run_watch, "ANNOUNCE_EVERY_S", 0.2)
    monkeypatch.setattr(run_watch, "REPORT_AT_S", (0.3, 0.8))
    monkeypatch.setattr(run_watch, "REPORT_THEN_EVERY_S", 60)
    monkeypatch.setattr(run_watch, "ASK_AFTER_S", 0.0)


async def _run(agent, command, timeout=20, stream=lambda _c: None, **kw):
    """A shell call the way the agent makes one: through the registry.

    A command that gets stopped here ends in ``exec``: the shell becomes it, so
    stopping leaves no process behind."""
    registry = ToolRegistry()
    registry.register(ShellTool())
    args = {"command": command, "timeout": timeout}
    async with run_watch.watching(agent, "shell", {**args, "_agent": agent}, stream, **kw) as seen:
        return await registry.execute("shell", args, stream_callback=seen)


async def _until(check, limit=8.0):
    for _ in range(int(limit / 0.05)):
        if check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("it never happened")


async def _stop(task):
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _facts(call=None, *, cores=None, quiet=None, stops=None, elapsed=331, busiest="qemu-x86_64", pid=7):
    call = call or run_watch.Call(name="shell", arguments={"command": "render --json --out part.glb"}, pid=pid)
    use = None if cores is None else proc_stats.TreeUse(2, cores, 4, 43.6, busiest)
    return run_watch.Facts(call=call, elapsed=elapsed, use=use, quiet=quiet, stops=stops)


# ── what the machine is doing ────────────────────────────────────────


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no figures here")
async def test_a_computing_command_and_a_waiting_one_are_told_apart():
    """Through a shell in between, as a real command runs."""
    busy = await asyncio.create_subprocess_shell(f"{BUSY}; true")
    idle = await asyncio.create_subprocess_shell("sleep 30; true")
    try:
        await asyncio.sleep(1.0)
        working, waiting = await asyncio.gather(proc_stats.measure(busy.pid), proc_stats.measure(idle.pid))
        assert working.cores > 0.3 and "ython" in working.busiest and working.count >= 2
        assert waiting.cores < run_watch._IDLE_CORES
        assert working.memory_mb > 1 and working.of_cores == os.cpu_count()
    finally:
        for process in (busy, idle):
            for pid in proc_stats._tree(process.pid, await _parents()) - {process.pid}:
                os.kill(pid, 9)
            await process.wait()


async def _parents():
    out = await (await asyncio.create_subprocess_exec(
        "ps", "-axo", "pid=,ppid=", stdout=asyncio.subprocess.PIPE)).communicate()
    return {int(a): int(b) for a, b in (r.split() for r in out[0].decode().splitlines() if r.strip())}


async def test_a_process_that_is_gone_has_no_figures():
    assert await proc_stats.measure(None) is None
    assert await proc_stats.measure(2 ** 22 + 12345) is None


def test_a_proc_stat_line_with_brackets_in_the_name():
    rest = "R 31180 1 1 0 -1 0 0 0 0 0 500 25 0 0 20 0 5 0 99 533000000 11148 18446"
    assert proc_stats._parse_stat(f"31183 (my (odd) name) {rest}") == ("my (odd) name", 31180, 525, 11148)
    assert proc_stats._parse_stat("garbage") is None


def test_ps_rows_and_the_tree_under_a_process():
    table = proc_stats._parse_ps(
        "  10   1  0.0  1000 /bin/sh\n  11  10 98,5 44592 /opt/my tools/qemu\n  12  11 1.5 100 x\n  99   1 50.0 5 other\nbad\n")
    assert table[11] == (10, 98.5, 44592, "qemu")
    assert proc_stats._tree(10, {p: r[0] for p, r in table.items()}) == {10, 11, 12}
    assert proc_stats._tree(5, {10: 1}) == set()


# ── the wording ──────────────────────────────────────────────────────


def test_the_report_says_what_runs_whether_it_works_and_when_it_is_stopped():
    assert _facts(cores=3.94, stops=(269, True)).report() == (
        "Still running after 5 min: `render --json --out part.glb`. "
        "It is working: 4 of 4 processor cores, 44 MB of memory (qemu-x86_64). "
        "Nothing printed yet. It is stopped if it prints nothing for another 4 min.")


def test_a_silent_idle_command_is_called_waiting_or_stuck():
    text = _facts(cores=0.01, stops=(30, False)).report()
    assert "almost no processor" in text and "stuck" in text and "It is working" not in text
    assert "It is stopped in 30 s if it isn't done by then." in text


def test_a_limit_that_did_not_stop_it_is_not_promised_again():
    late = _facts(cores=1.0, stops=(-125, False))
    assert "Its time limit passed 2 min ago, but it has not stopped." in late.report()
    assert "passed 125 seconds ago" in late.for_model() and "will be stopped" not in late.for_model()
    # Within the moment it takes to stop, nothing is claimed to have gone wrong.
    assert "It is stopped in 0 s" in _facts(cores=1.0, stops=(-2, False)).report()


def test_what_cannot_be_measured_is_left_out():
    text = _facts(cores=None).report()
    assert text == "Still running after 5 min: `render --json --out part.glb`. Nothing printed yet."
    # Another tool's silence means nothing, and it has no process here.
    fetch = run_watch.Call(name="web_fetch", arguments={"url": "https://example.com/a"})
    assert _facts(fetch).report() == "Still running after 5 min: Fetching: https://example.com/a."


def test_the_last_line_is_shown_with_its_age():
    call = run_watch.Call(name="shell", arguments={"command": "python scan.py"}, pid=1)
    call.saw("done 1/801\n")
    call.saw("[still running · 45 s · no new output for 30 s]\n")   # the shell's own heartbeat
    call.saw("10%\r55%\r\x1b[32mdone 120/801\x1b[0m\n")
    assert list(call.lines) == ["done 1/801", "done 120/801"]
    facts = _facts(call, cores=0.4, quiet=20)
    assert "Last line, 20 s ago: `done 120/801`" in facts.report()
    assert "40% of one processor core" in facts.report()
    assert facts.short() == "Running 5 min · 40% of one processor core · last output 20 s ago"


def test_the_command_is_shown_short_without_its_folder_or_its_secrets():
    def gist(command):
        return run_watch.gist(run_watch.Call(name="shell", arguments={"command": command}))

    assert gist("cd /home/me/x && cd 'a b'; make -j4") == "`make -j4`"
    assert len(gist("python " + "x" * 400)) <= run_watch._GIST_CHARS + 2
    assert gist("echo `date`\nls") == "`echo 'date' ls`"
    key = "sk-ant-api03-" + "Ab3dE" * 16
    assert key not in gist(f"curl -H 'x-api-key: {key}' https://api.example.com")


def test_the_sooner_limit_is_named():
    call = run_watch.Call(name="shell", arguments={}, silence_limit=100, wall_limit=1800)
    seconds, silent = call.stops_in()
    assert silent and 98 < seconds <= 100
    call.wall_limit = 50
    assert call.stops_in()[1] is False
    assert run_watch.Call(name="x", arguments={}).stops_in() is None


def test_reports_thin_out():
    due = [run_watch._next_report(i) for i in range(11)]
    assert due[:4] == [120, 300, 600, 900] and due == sorted(due)
    assert due[9] - due[8] == run_watch.REPORT_THEN_EVERY_S


# ── a running command ────────────────────────────────────────────────


async def test_a_long_command_announces_itself_and_reports(quick):
    agent = _Agent()
    task = asyncio.create_task(_run(agent, f"exec {BUSY}"))
    await _until(lambda: len(agent.said) >= 2)
    await _stop(task)
    assert agent.frames[0] == {"type": "tool_running", "tool": "shell", "seconds": 0}
    assert agent.frames[-1]["tool"] == ""                         # …and says when it is over
    source, text = agent.said[0]
    assert source == "watch" and text.startswith("Still running after") and "Nothing printed yet" in text
    assert "It is stopped if it prints nothing for another" in text   # the shell's limit, which a line restarts
    assert run_watch.current(agent) is None
    n = len(agent.said)
    await asyncio.sleep(0.4)
    assert len(agent.said) == n                                   # nothing after the end


async def test_a_short_command_says_nothing(monkeypatch):
    agent = _Agent()
    result = await _run(agent, "echo hi")
    assert result.success and "hi" in result.content
    assert agent.said == [] and agent.frames == []


async def test_the_command_still_streams_and_its_output_is_known(quick):
    agent, seen = _Agent(), []
    task = asyncio.create_task(_run(agent, "echo one; echo two; exec sleep 20", stream=seen.append))
    await _until(lambda: len(seen) >= 2)
    call = run_watch.current(agent)
    assert seen == ["one\n", "two\n"] and list(call.lines) == ["one", "two"]
    assert call.arguments == {"command": "echo one; echo two; exec sleep 20", "timeout": 20}   # nothing injected
    await _stop(task)


async def test_an_unwatched_turn_is_left_alone(quick):
    """A job, a visitor, a member, another agent's request."""
    agent = _Agent(watched=False)
    await _run(agent, "sleep 0.6")
    assert agent.said == [] and agent.frames == []
    assert await run_watch.ask(agent, "how far?") is None


async def test_a_stopped_command_ends_the_watch_too(quick):
    agent = _Agent()
    result = await _run(agent, "exec sleep 20", timeout=1)
    assert not result.success and "timed out after 1s" in result.error
    assert run_watch.current(agent) is None and agent.frames[-1]["tool"] == ""


async def test_a_tool_inside_a_tool_is_one_step(quick):
    agent = _Agent()
    async with run_watch.watching(agent, "custom_tools", {"action": "run"}, None):
        async with run_watch.watching(agent, "shell", {"command": "ls"}, None):
            assert run_watch.current(agent).name == "custom_tools"
            assert len(agent._running_calls) == 1
        assert run_watch.current(agent).name == "custom_tools"


async def test_waiting_for_the_person_is_not_reported_to_them(quick):
    agent = _Agent()
    async with run_watch.watching(agent, "ask_user", {}, None):
        assert run_watch.current(agent) is None


async def test_telegram_gets_a_report_by_its_own_door():
    """Not among the blurbs: those are folded into the answer and name files to send."""
    got = []

    class Tg:
        texts: list[str] = []

        def __call__(self, text, iteration=0):
            self.texts.append(text)

        def report(self, text):
            got.append(text)

    agent = types.SimpleNamespace(narration_callback=Tg())
    run_watch._say(agent, "Still running")
    assert got == ["Still running"] and agent.narration_callback.texts == []


# ── questions ────────────────────────────────────────────────────────


async def _asked(provider, question, *, command="echo step 3 of 9; exec sleep 20", **kw):
    agent = _Agent(provider)
    task = asyncio.create_task(_run(agent, command, **kw))
    await _until(lambda: run_watch.current(agent) and run_watch.current(agent).lines)
    try:
        return agent, await run_watch.ask(agent, question)
    finally:
        await _stop(task)


async def test_a_question_about_the_step_is_answered_from_the_run_itself(quick):
    provider = _Provider("ANSWER\nIt is on step 3 of 9.")
    agent, answer = await _asked(provider, "dokle si stigao?")
    assert answer.text == "It is on step 3 of 9." and answer.measured.startswith("Running")
    call = provider.calls[0]
    # The run's own request opens the prompt, unchanged, tools and all: the cache holds.
    assert call["messages"][:-1] == agent._turn_request_messages
    assert call["tools"] is agent._turn_request_tools
    asked = call["messages"][-1]
    assert asked.role == "user" and "dokle si stigao?" in asked.content
    assert "step 3 of 9" in asked.content and "not finished" in asked.content
    assert agent.usage == ["side_ask"]
    assert len(agent._turn_request_messages) == 2                # the run's list is not touched


@pytest.mark.parametrize("reply", [
    "LATER", "later", "LATER — it asks for more work", "", "Sure, I'll add the footer too!", "**LATER**\nok",
])
async def test_anything_else_waits_for_the_turn(quick, reply):
    """An instruction taken for a question would be lost."""
    agent, answer = await _asked(_Provider(reply), "also add a footer")
    assert answer is None
    assert run_watch.asked_note(agent) == ""


@pytest.mark.parametrize(("reply", "text"), [
    ("ANSWER\nWorking.", "Working."), ("**ANSWER**\n\nWorking.", "Working."),
    ("ANSWER: Working.\nStill.", "Working.\nStill."), ("Answer — Working.", "Working."),
])
def test_the_first_word_decides(reply, text):
    assert run_watch._parse(reply) == text


async def test_a_failed_model_call_leaves_a_message_waiting_and_the_button_answered(quick):
    _, waits = await _asked(_Provider(error=RuntimeError("down")), "how far?")
    assert waits is None
    _, pressed = await _asked(_Provider(error=RuntimeError("down")), "")
    assert pressed.text.startswith("Still running after") and "step 3 of 9" in pressed.text


async def test_a_slow_model_does_not_hold_the_person(quick, monkeypatch):
    monkeypatch.setattr(run_watch, "ASK_TIMEOUT_S", 0.1)
    _, pressed = await _asked(_Provider("late", wait=5), "")
    assert pressed.text.startswith("Still running after")


async def test_the_button_needs_no_verdict_word(quick):
    provider = _Provider("It is on step 3.")
    _, answer = await _asked(provider, "")
    assert answer.text == "It is on step 3."
    assert run_watch.WHATS_HAPPENING in provider.calls[0]["messages"][-1].content


async def test_with_nothing_running_a_message_waits_and_the_button_says_so():
    agent = _Agent()
    assert await run_watch.ask(agent, "how far?") is None
    assert "just finished" in (await run_watch.ask(agent)).text
    assert agent.provider.calls == []


async def test_a_step_that_just_began_is_not_asked_about(monkeypatch):
    monkeypatch.setattr(run_watch, "ASK_AFTER_S", 60)
    agent, answer = await _asked(_Provider("ANSWER\nx"), "how far?")
    assert answer is None and agent.provider.calls == []


async def test_what_the_privacy_gate_covers_is_not_shown_to_the_model(quick):
    provider = _Provider("ANSWER\nWorking.")
    await _asked(provider, "how far?", command="echo Ana Horvat; exec sleep 20", gated=True)
    facts = provider.calls[0]["messages"][-1].content.split("Measured just now")[1]
    assert "Ana Horvat" not in facts and "withheld" in facts


async def test_the_agent_learns_what_the_person_was_told_once(quick):
    agent, _ = await _asked(_Provider("ANSWER\nIt is on step 3."), "how far?")
    note = run_watch.asked_note(agent)
    assert "how far?" in note and "It is on step 3." in note
    assert run_watch.asked_note(agent) == ""


async def test_a_running_command_names_its_silence_as_what_stops_it():
    """Not the tool runner's own limit: that one lies past the longest a
    command may take, so it never ends a command that is still printing."""
    agent = _Agent()
    task = asyncio.create_task(_run(agent, "echo one; sleep 1; echo two; exec sleep 20", timeout=15))
    try:
        await _until(lambda: run_watch.current(agent) and run_watch.current(agent).printed == 1)
        call = run_watch.current(agent)
        await asyncio.sleep(0.6)
        seconds, silent = call.stops_in()
        assert silent and 13 < seconds < 14.6
        await _until(lambda: call.printed == 2)       # a line restarts the count
        seconds, silent = call.stops_in()
        assert silent and seconds > 14.6
        runner = call.deadline.at - asyncio.get_running_loop().time()
        assert runner > call.wall_limit - call.elapsed + 30
    finally:
        await _stop(task)
