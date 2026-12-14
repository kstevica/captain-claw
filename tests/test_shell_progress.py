"""A running command can be followed, and a long output keeps its end.

A research agent ran a 13-minute scan as ``python3 scan.py | tail -95``. The
script printed its progress, but the pipe held every line back, the chat showed
only "running a quick task", and the agent had to ask for a 3,000-second
timeout because silence is what the shell's timeout counts.

Now: Python runs unbuffered, so a script's lines arrive as printed; a command
that stays silent reports that it is still running; a long output comes back
with its start and its end; a timed-out command hands back what it last
printed; and the tool's description tells the model to print progress and not
to hide a long run behind ``tail``.
"""

from __future__ import annotations

import sys
import time

import pytest

from captain_claw.tools import shell as shell_mod
from captain_claw.tools.shell import HEARTBEAT_MARK, ShellTool, clip_output, heartbeat_line

PY = sys.executable


@pytest.fixture()
def fast_poll(monkeypatch):
    monkeypatch.setattr(shell_mod, "_POLL_SECONDS", 0.05)
    monkeypatch.setattr(shell_mod, "_HEARTBEAT_AFTER", 0.2)
    monkeypatch.setattr(shell_mod, "_HEARTBEAT_EVERY", 0.2)


# ── wording ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(("elapsed", "quiet", "had_output", "expected"), [
    (45, 45, False, "[still running · 45 s · no output yet]"),
    (372, 372, False, "[still running · 6 min · no output yet]"),
    (372, 125, True, "[still running · 6 min · no new output for 2 min]"),
    (3900, 30, True, "[still running · 1 h 5 min · no new output for 30 s]"),
])
def test_heartbeat_says_how_long_it_ran_and_how_long_it_was_quiet(elapsed, quiet, had_output, expected):
    line = heartbeat_line(elapsed, quiet, had_output)
    assert line == expected
    assert line.startswith(HEARTBEAT_MARK) and "\n" not in line


def test_the_description_asks_for_progress_and_warns_off_tail():
    text = ShellTool.description
    assert "progress" in text and "flush" in text
    assert "`tail`" in text and "`head`" in text
    assert "WITHOUT output" in text


# ── a long output keeps its start and its end ────────────────────────


def test_a_short_output_is_untouched():
    assert clip_output("done 3/3\nall good") == "done 3/3\nall good"


def test_a_long_output_keeps_whole_lines_from_both_ends():
    lines = [f"done {i}/5000" for i in range(1, 5001)] + ["TOTAL: 42 agreements", "exit ok"]
    clipped = clip_output("\n".join(lines))
    assert len(clipped) < shell_mod._MAX_OUTPUT_CHARS + 200
    assert clipped.startswith("done 1/5000\n")
    assert clipped.endswith("TOTAL: 42 agreements\nexit ok")      # the end is what matters
    assert "characters left out here" in clipped
    # No line is cut in half on either side of the gap.
    for line in clipped.split("\n"):
        assert line.startswith(("done ", "... [", "TOTAL", "exit")), line


# ── the running command ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_python_runs_unbuffered_so_lines_arrive_as_printed(tmp_path):
    script = tmp_path / "steps.py"
    script.write_text(
        "import os, time\n"
        "print('unbuffered=' + os.environ.get('PYTHONUNBUFFERED', ''))\n"   # no flush on purpose
        "time.sleep(1.2)\n"
        "print('done 2/2')\n"
    )
    seen: list[tuple[float, str]] = []
    started = time.monotonic()
    result = await ShellTool().execute(
        command=f"{PY} {script}", timeout=20,
        _stream_callback=lambda chunk: seen.append((time.monotonic() - started, chunk.strip())),
    )
    assert result.success, result.error
    assert [text for _, text in seen] == ["unbuffered=1", "done 2/2"]
    # The first line came while the script was still sleeping, not at its end.
    assert seen[1][0] - seen[0][0] > 0.8


@pytest.mark.asyncio
async def test_a_silent_command_says_it_is_still_running(fast_poll):
    seen: list[str] = []
    result = await ShellTool().execute(
        command=f"{PY} -c \"import time; time.sleep(1.0); print('finished')\"", timeout=20,
        _stream_callback=seen.append,
    )
    assert result.success, result.error
    beats = [c for c in seen if c.startswith(HEARTBEAT_MARK)]
    assert len(beats) >= 2 and all("no output yet" in b for b in beats)
    # The heartbeat is for whoever watches; the model's result never has it.
    assert result.content == "finished"


@pytest.mark.asyncio
async def test_a_heartbeat_does_not_keep_a_silent_command_alive(fast_poll, monkeypatch):
    monkeypatch.setattr(shell_mod, "_SCRIPT_MIN_TIMEOUT", 1)
    started = time.monotonic()
    result = await ShellTool().execute(
        command=f"{PY} -c \"import time; print('done 1/9', flush=True); time.sleep(30)\"",
        timeout=1, _stream_callback=lambda chunk: None,
    )
    # Heartbeats went out during that second of silence; it was stopped all the same.
    assert not result.success
    assert time.monotonic() - started < 10
    assert "of inactivity" in result.error
    assert "Last output before it was stopped:" in result.error and "done 1/9" in result.error


@pytest.mark.asyncio
async def test_a_command_that_prints_needs_no_heartbeat(fast_poll):
    seen: list[str] = []
    result = await ShellTool().execute(
        command=(f"{PY} -c \"import time\nfor i in range(8):\n"
                 "    print('done %d/8' % (i + 1)); time.sleep(0.1)\""),
        timeout=20, _stream_callback=seen.append,
    )
    assert result.success, result.error
    assert not [c for c in seen if c.startswith(HEARTBEAT_MARK)]
    assert result.content.splitlines()[-1] == "done 8/8"
